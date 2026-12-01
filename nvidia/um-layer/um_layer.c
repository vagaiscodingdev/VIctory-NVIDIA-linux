/*
 * SPDX-License-Identifier: MIT
 *
 * Unified title memory on NVIDIA's own Vulkan driver.
 *
 * The AMD build patches RADV (patches/mesa.patch) so that the card driver
 * shows its memory at the title's own addresses, to the processor and to the
 * card at once, through VkMemoryAliasInfoRADV. NVIDIA's driver cannot be
 * patched, so this implicit layer, which sits between Wine's winevulkan and
 * the driver, gives the same ABI with what the driver already has:
 *
 *  - The processor's side: every allocation of victory's own device is
 *    exported as a dma-buf. NVIDIA maps a dma-buf whole only (offset 0), so a
 *    piece of it is placed at a title address by mapping the buffer and moving
 *    the piece there with mremap.
 *  - The card's side: a host-pointer import inside the title's address space
 *    (vkd3d-proton's OpenExistingHeapFromAddress1) gets no memory; the buffer
 *    vkd3d binds to it is made sparse instead, and its 64 KiB pages are bound
 *    to the pools' memory (imported into that device from the same dma-buf)
 *    wherever the title shows them. The binds of everything the title changed
 *    go out on a queue of the layer's own before vkd3d's next submission, which
 *    waits for them, as RADV writes its page tables before a submission.
 *
 * What the card sees is kept in 64 KiB pages (NVIDIA's sparse page) where RADV
 * keeps 4 KiB ones: a page the title fills from two places at offsets that do
 * not line up is shown from the larger one, and counted.
 */

#define _GNU_SOURCE
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#include <errno.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#define EXPORT __attribute__((visibility("default")))

/* The ABI of patches/mesa.patch (src/amd/vulkan/radv_um.h). */
#define STYPE_MEMORY_ALIAS_INFO ((VkStructureType)1000999001)
#define ALIAS_SPACE 0x80000000u
#define ALIAS_HIDDEN 0x40000000u
#define ALIAS_REVEAL 0x20000000u

typedef struct {
   VkStructureType sType;
   const void *pNext;
   void *pAddress;
   VkDeviceSize size;
   uint32_t protection;
} AliasInfo;

#define PAGE (64ull << 10)
#define SPARSE_AT_LEAST (1ull << 30)
#define SMALL 4096ull

/* ------------------------------------------------------------------------ */
/* Logging                                                                  */

static int log_level = -1;

static int
level(void)
{
   if (log_level < 0) {
      const char *e = getenv("VICTORY_UM_LOG");
      log_level = e ? atoi(e) : 1;
   }
   return log_level;
}

/* How long a page of title memory in RAM must have been released before its
 * binding is taken off the card ahead of time, in ms (VICTORY_UM_RELEASE_MS,
 * 500; 0: never, the card keeps what it was shown until something else is
 * bound there). Undoing a binding of RAM costs NVIDIA's driver ~0.16 ms a
 * range (RTX 4070, driver 615; card memory 0.014 ms), and the title maps
 * thousands of pages a second while it streams, nearly all of them where it
 * had released others: bound over those, every frame waited for seconds. */
static int
release_ms(void)
{
   static int ms = -1;
   if (ms < 0) {
      const char *e = getenv("VICTORY_UM_RELEASE_MS");
      ms = e && *e ? atoi(e) : 500;
      if (ms < 0)
         ms = 0;
   }
   return ms;
}

static void
say(int at, const char *fmt, ...)
{
   if (level() < at)
      return;
   va_list ap;
   va_start(ap, fmt);
   fprintf(stderr, "um-layer: ");
   vfprintf(stderr, fmt, ap);
   fputc('\n', stderr);
   va_end(ap);
}

static int64_t
now_ns(void)
{
   struct timespec t;
   clock_gettime(CLOCK_MONOTONIC, &t);
   return (int64_t)t.tv_sec * 1000000000ll + t.tv_nsec;
}

/* ------------------------------------------------------------------------ */
/* A map of 64-bit keys                                                     */

typedef struct {
   uint64_t *keys;
   void **values;
   size_t cap, len, dead;
} Map;

#define EMPTY 0
#define TOMB UINT64_MAX

static size_t
map_slot(uint64_t k, size_t cap)
{
   k ^= k >> 33;
   k *= 0xff51afd7ed558ccdull;
   k ^= k >> 33;
   return (size_t)k & (cap - 1);
}

static void map_put(Map *m, uint64_t k, void *v);

static void
map_grow(Map *m)
{
   Map old = *m;
   m->cap = old.cap ? old.cap * 2 : 64;
   while (old.len * 2 >= m->cap)
      m->cap *= 2;
   m->keys = calloc(m->cap, sizeof(*m->keys));
   m->values = calloc(m->cap, sizeof(*m->values));
   m->len = m->dead = 0;
   for (size_t i = 0; i < old.cap; i++)
      if (old.keys[i] != EMPTY && old.keys[i] != TOMB)
         map_put(m, old.keys[i], old.values[i]);
   free(old.keys);
   free(old.values);
}

static void
map_put(Map *m, uint64_t k, void *v)
{
   if ((m->len + m->dead + 1) * 2 > m->cap)
      map_grow(m);
   size_t i = map_slot(k, m->cap);
   size_t tomb = SIZE_MAX;
   while (m->keys[i] != EMPTY) {
      if (m->keys[i] == k) {
         m->values[i] = v;
         return;
      }
      if (m->keys[i] == TOMB && tomb == SIZE_MAX)
         tomb = i;
      i = (i + 1) & (m->cap - 1);
   }
   if (tomb != SIZE_MAX) {
      i = tomb;
      m->dead--;
   }
   m->keys[i] = k;
   m->values[i] = v;
   m->len++;
}

static void *
map_get(const Map *m, uint64_t k)
{
   if (!m->cap || k == EMPTY || k == TOMB)
      return NULL;
   size_t i = map_slot(k, m->cap);
   while (m->keys[i] != EMPTY) {
      if (m->keys[i] == k)
         return m->values[i];
      i = (i + 1) & (m->cap - 1);
   }
   return NULL;
}

static void *
map_take(Map *m, uint64_t k)
{
   if (!m->cap || k == EMPTY || k == TOMB)
      return NULL;
   size_t i = map_slot(k, m->cap);
   while (m->keys[i] != EMPTY) {
      if (m->keys[i] == k) {
         void *v = m->values[i];
         m->keys[i] = TOMB;
         m->values[i] = NULL;
         m->len--;
         m->dead++;
         return v;
      }
      i = (i + 1) & (m->cap - 1);
   }
   return NULL;
}

/* ------------------------------------------------------------------------ */
/* Instances and devices                                                    */

typedef struct Instance {
   VkInstance instance;
   PFN_vkGetInstanceProcAddr gipa;
   PFN_vkDestroyInstance DestroyInstance;
   PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties;
   PFN_vkGetPhysicalDeviceMemoryProperties2 GetPhysicalDeviceMemoryProperties2;
   PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties;
   PFN_vkGetPhysicalDeviceFeatures GetPhysicalDeviceFeatures;
   PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties;
   bool victory; /* victory's own instance (crate::um), not vkd3d-proton's */
} Instance;

typedef struct Queue {
   VkQueue queue;
   VkSemaphore done;  /* signalled by every submission of this queue */
   uint64_t value;    /* the last value a submission signals */
} Queue;

typedef struct Free {
   VkDeviceMemory memory;
   uint64_t *values; /* per queue, what must be reached first */
   uint32_t queues;
   uint64_t unbound; /* the early unbinds' timeline value to reach first */
} Free;

typedef struct Range {
   uint64_t start, end;
} Range;

typedef struct Window {
   VkBuffer buffer;
   uint64_t start, size;
} Window;

typedef struct Device {
   VkDevice device;
   Instance *instance;
   VkPhysicalDevice physical;
   VkPhysicalDeviceMemoryProperties memory;
   bool um; /* victory's own device: its memory is title memory */
   PFN_vkGetDeviceProcAddr gdpa;
   PFN_vkSetDeviceLoaderData set_loader_data;

#define F(name) PFN_vk##name name
   F(DestroyDevice);
   F(GetDeviceQueue);
   F(AllocateMemory);
   F(FreeMemory);
   F(MapMemory);
   F(UnmapMemory);
   F(MapMemory2);
   F(UnmapMemory2);
   F(GetMemoryFdKHR);
   F(GetMemoryFdPropertiesKHR);
   F(GetMemoryHostPointerPropertiesEXT);
   F(CreateBuffer);
   F(DestroyBuffer);
   F(GetBufferMemoryRequirements);
   F(GetBufferMemoryRequirements2);
   F(BindBufferMemory);
   F(BindBufferMemory2);
   F(QueueSubmit);
   F(QueueSubmit2);
   F(QueueBindSparse);
   F(QueueWaitIdle);
   F(CreateSemaphore);
   F(DestroySemaphore);
   F(GetSemaphoreCounterValue);
   F(WaitSemaphores);
   F(GetDeviceMemoryCommitment);
   F(CreatePipelineCache);
   F(GetPipelineCacheData);
   F(DestroyPipelineCache);
   F(DestroyPipeline);
   F(CreateComputePipelines);
   F(CreateGraphicsPipelines);
   F(CreateShaderModule);
#undef F

   /* The card's side, on a device that opens title memory. */
   VkQueue bind_queue;
   uint32_t bind_family;
   VkSemaphore bound;   /* timeline: binds of the layer's queue */
   uint64_t bound_value;
   pthread_mutex_t bind_lock; /* the layer's queue */
   /* When each of the last BIND_TIMES bind values was sent (ns), and the last
    * value seen done by a submission: how long the card took over them. */
   /* Early unbinds of released RAM pages (release_unbinds): their queue, its
    * timeline, the last value sent, and per page of the title's space the
    * value its unbind signals (0: none pending). A bind of such a page waits
    * for it. */
   VkQueue unbind_queue;
   VkSemaphore unbound;
   uint64_t unbound_value;
   uint32_t *unbinding;
   int64_t bind_sent[1024];
   uint32_t bind_pages[1024]; /* ranges each sending bound (pages, joined where contiguous, in each window) */
   uint64_t bind_seen;
   Queue *queues;
   uint32_t queue_count, queue_cap;
   Window *windows;
   uint32_t window_count, window_cap;
   Range *dirty;
   uint32_t dirty_count, dirty_cap;
   uint64_t *table; /* per 64 KiB page of the title's space: pool id << 32 | page + 1 */
   Free *frees;
   uint32_t free_count, free_cap;
   Map buffers; /* sparse buffers made of host-memory buffers: VkBuffer -> size + 1 */
} Device;

static pthread_mutex_t objects_lock = PTHREAD_MUTEX_INITIALIZER;
/* (Defined with the pipeline counting below.) */
static pthread_mutex_t pipes_lock;
static FILE *pipedump;
static uint64_t fnv(uint64_t h, const void *data, size_t n);
static Map instances; /* dispatch key -> Instance */
static Map devices;   /* dispatch key -> Device */

static void *
key(const void *dispatchable)
{
   return *(void **)dispatchable;
}

static Instance *
instance_of(const void *dispatchable)
{
   pthread_mutex_lock(&objects_lock);
   Instance *i = map_get(&instances, (uint64_t)(uintptr_t)key(dispatchable));
   pthread_mutex_unlock(&objects_lock);
   return i;
}

static Device *
device_of(const void *dispatchable)
{
   pthread_mutex_lock(&objects_lock);
   Device *d = map_get(&devices, (uint64_t)(uintptr_t)key(dispatchable));
   pthread_mutex_unlock(&objects_lock);
   return d;
}

/* ------------------------------------------------------------------------ */
/* Unified memory state                                                     */

typedef struct Import {
   Device *device;
   VkDeviceMemory memory;
} Import;

/* A second handle on a pool's card memory, mapped by the driver and its piece
 * moved to a title address. NVIDIA's dma-buf mapping of card memory (BAR, with
 * resizable BAR on, driver 615) shows the wrong pages past the first physically
 * contiguous run, while vkMapMemory's is right; a moved piece of a driver
 * mapping stays right only while that mapping stands, so every place card
 * memory is shown at holds a handle of its own until it goes. A handle is not
 * mapped a second time: the driver hands back the address of its first mapping
 * then, where the layer keeps only a reservation. */
typedef struct Slot {
   VkDeviceMemory memory;
   uint32_t refs;
} Slot;

typedef struct Pool {
   uint32_t id;
   Device *owner;
   VkDeviceMemory memory;
   uint64_t size;
   int fd;
   uint32_t type;
   bool card; /* device-local: shown to the processor through slots */
   uint32_t aliases;
   Import *imports;
   uint32_t import_count;
   Slot **slots; /* all live ones, to free them with the pool */
   uint32_t slot_count;
} Pool;

typedef struct Alias {
   uint64_t start, size, offset;
   Pool *pool;
   Slot *slot;
   bool cpu, card;
} Alias;

typedef struct Mirror {
   uint64_t magic;
   uint64_t start, size;
   Device *device;
} Mirror;
#define MIRROR_MAGIC 0x6d6972726f72756dull

static struct {
   pthread_mutex_t lock;
   uint64_t space_start, space_end;
   Alias *aliases; /* sorted by start, not overlapping */
   size_t alias_count, alias_cap;
   Map pools;   /* VkDeviceMemory of victory's device -> Pool */
   Map ids;     /* pool id -> Pool */
   Map mirrors; /* fake VkDeviceMemory -> Mirror */
   uint32_t next_id;
   Device *users[16]; /* devices with windows */
   uint32_t user_count;
   uint64_t counts[64];
   int64_t said;
   pthread_cond_t wake;  /* something for the card to be shown */
   bool pending, flusher, unbinder;
} um = {.lock = PTHREAD_MUTEX_INITIALIZER, .next_id = 1, .wake = PTHREAD_COND_INITIALIZER};

enum {
   C_MAPS,
   C_UNMAPS,
   C_REVEALS,
   C_PLACE_FAILS,
   C_BINDS,
   C_BIND_CALLS,
   C_SPLIT,
   C_UNALIGNED,
   C_UNBINDS,
   C_FLUSH_NS,
   C_IMPORTS,
   C_FREES,
   C_SUBMITS,      /* submissions of a device that opens title memory */
   C_WAITED,       /* of them, ones that found the layer's binds not yet done */
   C_FLUSH_MAX_NS, /* the longest flush */
   C_SLOTS,        /* handles made for card memory shown to the processor */
   C_SLOT_NS,      /* time making them */
   C_BIND_LATE_MAX_NS, /* since the last line: the longest from a bind's sending to a submission seeing it done */
   C_BIND_LATE,        /* since the last line: binds seen done 100 ms or more after they were sent */
   C_BIND_BEHIND_MAX,  /* since the last line: the most bind sendings not yet done at a submission */
   C_REBINDS,          /* pages bound over a page already bound, */
   C_REBINDS_RAM,      /* of them over one of a pool in RAM: NVIDIA takes ~0.16 ms (idle) to undo each such range */
   C_RANGES,           /* ranges sent (pages joined where contiguous, in every window) */
   C_MAP_LIVE,         /* pages mapped over a page the title still had mapped */
   C_MAP_RELEASED,     /* pages mapped where the title had released one: by how long before, */
   C_MAP_RELEASED_100MS, /* under 100 ms, */
   C_MAP_RELEASED_1S,  /* under a second, */
   C_MAP_RELEASED_10S, /* under 10 s (the rest longer) */
   C_EARLY_PAGES,      /* pages taken off the card ahead of time (release_unbinds) */
   C_EARLY_RANGES,     /* in ranges, in every window */
   C_EARLY_SEEN,       /* released pages looked at, and why they stay: */
   C_EARLY_AGAIN,      /* released again or mapped since, */
   C_EARLY_WANTED,     /* something shown there again, */
   C_EARLY_UNBOUND,    /* nothing bound there, */
   C_EARLY_CARD,       /* card memory there */
};
#define BIND_TIMES 1024

/* Memory held through the layer, for the memory line: by where it lies (the
 * card's own memory or RAM) and what it is for. */
enum { K_IMAGE, K_BUFFER, K_OTHER, K_IMPORT, K_TITLE, K_KINDS };
static const char *const kind_names[K_KINDS] = {"images", "buffers", "blocks", "imports", "title pools"};
static pthread_mutex_t held_lock = PTHREAD_MUTEX_INITIALIZER;
static Map held;                        /* VkDeviceMemory -> size << 8 | card << 4 | kind */
static uint64_t held_bytes[2][K_KINDS]; /* [on the card][kind] */
static uint64_t held_count[2][K_KINDS];
static Device *watched; /* the first device not victory's: its card's budget is said */

static void
held_add(Device *d, const VkMemoryAllocateInfo *info, VkDeviceMemory memory, int kind)
{
   const bool card = (d->memory.memoryTypes[info->memoryTypeIndex].propertyFlags &
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
   pthread_mutex_lock(&held_lock);
   map_put(&held, (uint64_t)memory, (void *)(uintptr_t)(info->allocationSize << 8 | (uint64_t)card << 4 | kind));
   held_bytes[card][kind] += info->allocationSize;
   held_count[card][kind]++;
   pthread_mutex_unlock(&held_lock);
}

static void
held_drop(VkDeviceMemory memory)
{
   pthread_mutex_lock(&held_lock);
   const uint64_t v = (uintptr_t)map_take(&held, (uint64_t)memory);
   if (v) {
      const int kind = v & 15, card = (v >> 4) & 1;
      held_bytes[card][kind] -= v >> 8;
      held_count[card][kind]--;
   }
   pthread_mutex_unlock(&held_lock);
}

/* The card's budget and use as the driver says them (VK_EXT_memory_budget),
 * and what the layer saw allocated, with the time of day (UTC). */
static void
memory_line(void)
{
   char budget[512] = "";
   pthread_mutex_lock(&objects_lock);
   Device *d = watched;
   if (d && d->instance->GetPhysicalDeviceMemoryProperties2) {
      VkPhysicalDeviceMemoryBudgetPropertiesEXT b = {.sType =
                                                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
      VkPhysicalDeviceMemoryProperties2 p = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, .pNext = &b};
      d->instance->GetPhysicalDeviceMemoryProperties2(d->physical, &p);
      size_t n = 0;
      for (uint32_t h = 0; h < p.memoryProperties.memoryHeapCount && n < sizeof(budget) - 80; h++)
         n += snprintf(budget + n, sizeof(budget) - n, "%sheap %u%s: %llu of %llu MB (size %llu)", h ? ", " : "", h,
                       p.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT ? " (card)" : "",
                       (unsigned long long)(b.heapUsage[h] >> 20), (unsigned long long)(b.heapBudget[h] >> 20),
                       (unsigned long long)(p.memoryProperties.memoryHeaps[h].size >> 20));
   }
   pthread_mutex_unlock(&objects_lock);
   char kinds[2][256];
   pthread_mutex_lock(&held_lock);
   for (int card = 0; card < 2; card++) {
      size_t n = 0;
      for (int k = 0; k < K_KINDS; k++)
         n += snprintf(kinds[card] + n, sizeof(kinds[card]) - n, "%s%s %llu MB (%llu)", k ? ", " : "", kind_names[k],
                       (unsigned long long)(held_bytes[card][k] >> 20), (unsigned long long)held_count[card][k]);
   }
   pthread_mutex_unlock(&held_lock);
   char when[16];
   struct tm tm;
   time_t t = time(NULL);
   strftime(when, sizeof(when), "%H:%M:%S", gmtime_r(&t, &tm));
   say(1, "memory at %s UTC: %s; allocated on the card: %s; in RAM: %s", when, budget, kinds[1], kinds[0]);
}

static void
stats(void)
{
   if (level() < 1)
      return;
   int64_t t = now_ns();
   if (t - um.said < 10000000000ll)
      return;
   um.said = t;
   say(1,
       "%llu maps, %llu unmaps, %llu reveals (%llu not placed); card: %llu pages bound in %llu calls (%.1f ms), "
       "%llu unbound, %llu shared pages split, %llu unaligned; %llu imports, %llu pools freed; %zu aliases; "
       "%llu of %llu submissions waited for binds not done, longest flush %.2f ms; "
       "%llu card memory handles (%.1f ms); since the last line, binds done at most %.1f ms after sending, "
       "%llu of them 100 ms or more, at most %llu sendings behind; in all %llu ranges sent, %llu pages bound over others, %llu of them over RAM; "
       "pages mapped over ones still mapped %llu, where released %llu (under 100 ms before %llu, under 1 s %llu, under 10 s %llu); released pages taken off the card ahead of time %llu, in %llu ranges (looked at %llu: released or mapped again %llu, shown again %llu, nothing bound %llu, card memory %llu)",
       (unsigned long long)um.counts[C_MAPS], (unsigned long long)um.counts[C_UNMAPS],
       (unsigned long long)um.counts[C_REVEALS], (unsigned long long)um.counts[C_PLACE_FAILS],
       (unsigned long long)um.counts[C_BINDS], (unsigned long long)um.counts[C_BIND_CALLS],
       um.counts[C_FLUSH_NS] / 1e6, (unsigned long long)um.counts[C_UNBINDS],
       (unsigned long long)um.counts[C_SPLIT], (unsigned long long)um.counts[C_UNALIGNED],
       (unsigned long long)um.counts[C_IMPORTS], (unsigned long long)um.counts[C_FREES], um.alias_count,
       (unsigned long long)um.counts[C_WAITED], (unsigned long long)um.counts[C_SUBMITS],
       um.counts[C_FLUSH_MAX_NS] / 1e6, (unsigned long long)um.counts[C_SLOTS], um.counts[C_SLOT_NS] / 1e6,
       um.counts[C_BIND_LATE_MAX_NS] / 1e6, (unsigned long long)um.counts[C_BIND_LATE],
       (unsigned long long)um.counts[C_BIND_BEHIND_MAX], (unsigned long long)um.counts[C_RANGES],
       (unsigned long long)um.counts[C_REBINDS], (unsigned long long)um.counts[C_REBINDS_RAM],
       (unsigned long long)um.counts[C_MAP_LIVE], (unsigned long long)um.counts[C_MAP_RELEASED],
       (unsigned long long)um.counts[C_MAP_RELEASED_100MS], (unsigned long long)um.counts[C_MAP_RELEASED_1S],
       (unsigned long long)um.counts[C_MAP_RELEASED_10S], (unsigned long long)um.counts[C_EARLY_PAGES],
       (unsigned long long)um.counts[C_EARLY_RANGES], (unsigned long long)um.counts[C_EARLY_SEEN],
       (unsigned long long)um.counts[C_EARLY_AGAIN], (unsigned long long)um.counts[C_EARLY_WANTED],
       (unsigned long long)um.counts[C_EARLY_UNBOUND], (unsigned long long)um.counts[C_EARLY_CARD]);
   um.counts[C_BIND_LATE_MAX_NS] = um.counts[C_BIND_LATE] = um.counts[C_BIND_BEHIND_MAX] = 0;
   memory_line();
}

/* First alias whose end is past `start`. */
static size_t
alias_first(uint64_t start)
{
   size_t lo = 0, hi = um.alias_count;
   while (lo < hi) {
      size_t mid = (lo + hi) / 2;
      if (um.aliases[mid].start + um.aliases[mid].size <= start)
         lo = mid + 1;
      else
         hi = mid;
   }
   return lo;
}

static void
alias_insert_at(size_t i, Alias a)
{
   if (um.alias_count == um.alias_cap) {
      um.alias_cap = um.alias_cap ? um.alias_cap * 2 : 1024;
      um.aliases = realloc(um.aliases, um.alias_cap * sizeof(*um.aliases));
   }
   memmove(&um.aliases[i + 1], &um.aliases[i], (um.alias_count - i) * sizeof(*um.aliases));
   um.aliases[i] = a;
   um.alias_count++;
   a.pool->aliases++;
   if (a.slot)
      a.slot->refs++;
}

static void
slot_release(Pool *pool, Slot *slot)
{
   if (!slot || --slot->refs)
      return;
   for (uint32_t i = 0; i < pool->slot_count; i++)
      if (pool->slots[i] == slot) {
         pool->slots[i] = pool->slots[--pool->slot_count];
         break;
      }
   /* The driver unmaps the reservation left where it mapped the handle. */
   pool->owner->FreeMemory(pool->owner->device, slot->memory, NULL);
   free(slot);
}

static void
alias_remove_at(size_t i)
{
   um.aliases[i].pool->aliases--;
   slot_release(um.aliases[i].pool, um.aliases[i].slot);
   memmove(&um.aliases[i], &um.aliases[i + 1], (um.alias_count - i - 1) * sizeof(*um.aliases));
   um.alias_count--;
}

/* Takes [start, end) out of the aliases; with `reserve`, what the processor
 * saw there becomes an inaccessible reservation again. */
static void
alias_drop(uint64_t start, uint64_t end, bool reserve)
{
   size_t i = alias_first(start);
   while (i < um.alias_count && um.aliases[i].start < end) {
      Alias *a = &um.aliases[i];
      const uint64_t a_end = a->start + a->size;
      const uint64_t from = a->start > start ? a->start : start;
      const uint64_t to = a_end < end ? a_end : end;
      if (reserve && a->cpu)
         mmap((void *)(uintptr_t)from, to - from, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE,
              -1, 0);
      if (a->start < start && a_end > end) {
         Alias tail = *a;
         tail.start = end;
         tail.size = a_end - end;
         tail.offset = a->offset + (end - a->start);
         a->size = start - a->start;
         alias_insert_at(i + 1, tail);
         return;
      }
      if (a->start < start) {
         a->size = start - a->start;
         i++;
      } else if (a_end > end) {
         a->offset += end - a->start;
         a->size = a_end - end;
         a->start = end;
         i++;
      } else {
         alias_remove_at(i);
      }
   }
}

static void
dirty(uint64_t start, uint64_t end)
{
   for (uint32_t u = 0; u < um.user_count; u++) {
      Device *d = um.users[u];
      if (d->dirty_count) {
         Range *last = &d->dirty[d->dirty_count - 1];
         if (start <= last->end && end >= last->start) {
            last->start = start < last->start ? start : last->start;
            last->end = end > last->end ? end : last->end;
            continue;
         }
      }
      if (d->dirty_count == d->dirty_cap) {
         d->dirty_cap = d->dirty_cap ? d->dirty_cap * 2 : 256;
         d->dirty = realloc(d->dirty, d->dirty_cap * sizeof(*d->dirty));
      }
      d->dirty[d->dirty_count++] = (Range){start, end};
   }
   if (um.flusher && !um.pending) {
      um.pending = true;
      pthread_cond_signal(&um.wake);
   }
}

static Slot *
slot_take(Pool *pool)
{
   Device *d = pool->owner;
   const int64_t t0 = now_ns();
   VkMemoryGetFdInfoKHR get = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
      .memory = pool->memory,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
   };
   int fd = -1;
   if (d->GetMemoryFdKHR(d->device, &get, &fd))
      return NULL;
   VkImportMemoryFdInfoKHR import = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
      .fd = fd,
   };
   VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &import,
      .allocationSize = pool->size,
      .memoryTypeIndex = pool->type,
   };
   VkDeviceMemory memory;
   if (d->AllocateMemory(d->device, &info, NULL, &memory)) {
      close(fd);
      return NULL;
   }
   Slot *slot = calloc(1, sizeof(*slot));
   slot->memory = memory;
   pool->slots = realloc(pool->slots, (pool->slot_count + 1) * sizeof(*pool->slots));
   pool->slots[pool->slot_count++] = slot;
   um.counts[C_SLOTS]++;
   um.counts[C_SLOT_NS] += now_ns() - t0;
   return slot;
}

/* Card memory: a driver mapping of a handle of its own, the piece moved. */
static Slot *
place_card(Pool *pool, uint64_t offset, uint64_t size, uint64_t at)
{
   Device *d = pool->owner;
   Slot *slot = slot_take(pool);
   if (!slot) {
      say(1, "pool %u: no second handle on its card memory", pool->id);
      return NULL;
   }
   void *mapped = NULL;
   if (d->MapMemory(d->device, slot->memory, offset, size, 0, &mapped) || !mapped ||
       ((uintptr_t)mapped & (SMALL - 1))) {
      slot->refs = 1;
      slot_release(pool, slot);
      return NULL;
   }
   if (mremap(mapped, size, size, MREMAP_MAYMOVE | MREMAP_FIXED, (void *)(uintptr_t)at) == MAP_FAILED) {
      say(1, "a piece of card memory not moved to %#llx (%s)", (unsigned long long)at, strerror(errno));
      slot->refs = 1;
      slot_release(pool, slot);
      return NULL;
   }
   /* Keeps the driver's address taken until it unmaps it itself. */
   mmap(mapped, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0);
   return slot;
}

/* The processor sees `size` bytes of `pool` from `offset` at `at`. */
static bool
place(Pool *pool, uint64_t offset, uint64_t size, uint64_t at, int prot)
{
   void *whole = mmap(NULL, offset + size, prot, MAP_SHARED, pool->fd, 0);
   if (whole == MAP_FAILED) {
      say(1, "the pool's memory not mapped (%s)", strerror(errno));
      return false;
   }
   void *moved = mremap((char *)whole + offset, size, size, MREMAP_MAYMOVE | MREMAP_FIXED, (void *)(uintptr_t)at);
   if (offset)
      munmap(whole, offset);
   if (moved == MAP_FAILED) {
      say(1, "a piece of the pool not moved to %#llx (%s)", (unsigned long long)at, strerror(errno));
      munmap((char *)whole + offset, size);
      return false;
   }
   return true;
}

/* When the title last released each 64 KiB page of its space (ms since the
 * layer started, 0: mapped or never released): for the counts of what maps
 * land on, and for the early unbinds (release_unbinds). */
static uint32_t *released;
static int64_t released_epoch;
/* Released ranges in the order they were released, for the early unbinds. */
typedef struct Release {
   uint64_t start, end;
   uint32_t ms;
} Release;
static Release *releases;
static size_t release_count, release_cap, release_head;

/* ms since the first ask (never 0) */
static uint32_t
release_clock(void)
{
   if (!released_epoch)
      released_epoch = now_ns();
   const int64_t ms = (now_ns() - released_epoch) / 1000000;
   return ms > 0 ? (uint32_t)ms : 1;
}

static uint32_t *
released_at(uint64_t at)
{
   if (!um.space_end || at < um.space_start || at >= um.space_end)
      return NULL;
   if (!released)
      released = calloc((um.space_end - um.space_start) / PAGE, sizeof(*released));
   return released ? &released[(at - um.space_start) / PAGE] : NULL;
}

/* A map of [at, at + size): what each page it covers had before. */
static void
count_map_onto(uint64_t at, uint64_t size)
{
   const int64_t ms = release_clock();
   for (uint64_t p = at & ~(PAGE - 1); p < at + size; p += PAGE) {
      uint32_t *r = released_at(p);
      if (!r)
         continue;
      if (*r) {
         const int64_t age = ms - (int64_t)*r;
         um.counts[C_MAP_RELEASED]++;
         um.counts[age < 100 ? C_MAP_RELEASED_100MS : age < 1000 ? C_MAP_RELEASED_1S : age < 10000 ? C_MAP_RELEASED_10S : C_MAP_RELEASED]
            += age < 10000;
         *r = 0;
      } else {
         for (size_t i = alias_first(p); i < um.alias_count && um.aliases[i].start < p + PAGE; i++)
            if (um.aliases[i].card) {
               um.counts[C_MAP_LIVE]++;
               break;
            }
      }
   }
}

static void
count_release(uint64_t at, uint64_t size)
{
   const uint32_t ms = release_clock();
   for (uint64_t p = at & ~(PAGE - 1); p < at + size; p += PAGE) {
      uint32_t *r = released_at(p);
      if (r)
         *r = ms;
   }
   if (release_ms() <= 0)
      return;
   if (release_count == release_cap) {
      /* (what was taken from the front is dropped first) */
      if (release_head) {
         memmove(releases, releases + release_head, (release_count - release_head) * sizeof(*releases));
         release_count -= release_head;
         release_head = 0;
      }
      if (release_count == release_cap) {
         release_cap = release_cap ? release_cap * 2 : 4096;
         releases = realloc(releases, release_cap * sizeof(*releases));
      }
   }
   releases[release_count++] = (Release){at, at + size, ms};
}

static VkResult
alias_map(Device *d, Pool *pool, uint64_t offset, uint64_t size, uint64_t at, uint32_t prot)
{
   if (!size || ((offset | size | at) & (SMALL - 1)) || offset + size > pool->size)
      return VK_ERROR_MEMORY_MAP_FAILED;
   const int cpu = prot & (PROT_READ | PROT_WRITE);
   Slot *slot = NULL;
   if (cpu && pool->card) {
      if (!(slot = place_card(pool, offset, size, at))) {
         um.counts[C_PLACE_FAILS]++;
         return VK_ERROR_MEMORY_MAP_FAILED;
      }
   } else if (cpu && !place(pool, offset, size, at, cpu)) {
      um.counts[C_PLACE_FAILS]++;
      return VK_ERROR_MEMORY_MAP_FAILED;
   }
   if (slot)
      slot->refs++; /* held across the drop below, which may free the slot's old place */
   if (level() >= 1 || release_ms() > 0)
      count_map_onto(at, size);
   alias_drop(at, at + size, false);
   Alias a = {
      .start = at,
      .size = size,
      .offset = offset,
      .pool = pool,
      .slot = slot,
      .cpu = cpu != 0,
      .card = !(prot & ALIAS_HIDDEN),
   };
   alias_insert_at(alias_first(at), a);
   if (slot)
      slot->refs--;
   if (a.card)
      dirty(at, at + size);
   um.counts[C_MAPS]++;
   (void)d;
   return VK_SUCCESS;
}

static VkResult
alias_reveal(uint64_t at, uint64_t size)
{
   if (!size || ((at | size) & (SMALL - 1)))
      return VK_ERROR_MEMORY_MAP_FAILED;
   const uint64_t end = at + size;
   for (size_t i = alias_first(at); i < um.alias_count && um.aliases[i].start < end; i++) {
      Alias *a = &um.aliases[i];
      if (a->card)
         continue;
      a->card = true;
      dirty(a->start, a->start + a->size);
      um.counts[C_REVEALS]++;
   }
   return VK_SUCCESS;
}

static VkResult
alias_unmap(uint64_t at, uint64_t size)
{
   if (!size || ((at | size) & (SMALL - 1)))
      return VK_ERROR_MEMORY_MAP_FAILED;
   /* As RADV keeps them: what the card was shown stays until something else is. */
   alias_drop(at, at + size, true);
   if (level() >= 1 || release_ms() > 0)
      count_release(at, size);
   um.counts[C_UNMAPS]++;
   return VK_SUCCESS;
}

/* ------------------------------------------------------------------------ */
/* The card's side                                                          */

static void *flusher(void *);
static void *unbinder(void *);

static void
user_add(Device *d)
{
   for (uint32_t u = 0; u < um.user_count; u++)
      if (um.users[u] == d)
         return;
   if (um.user_count < 16)
      um.users[um.user_count++] = d;
   /* VICTORY_UM_FLUSH_THREAD=1: binds go out from a thread of the layer's as the
    * title maps, so that a submission rarely has them to make or to wait for.
    * Off: under stress_layer.c (four threads mapping ~50,000 times a second) it
    * stalls; the game maps ~650 times a second. */
   if (d->unbind_queue && !um.unbinder) {
      pthread_t t;
      if (!pthread_create(&t, NULL, unbinder, NULL)) {
         pthread_detach(t);
         um.unbinder = true;
         say(1, "released pages of RAM are taken off the card %d ms after their release (VICTORY_UM_RELEASE_MS)", release_ms());
      }
   }
   const char *e = getenv("VICTORY_UM_FLUSH_THREAD");
   if (!um.flusher && e && !strcmp(e, "1")) {
      pthread_t t;
      if (!pthread_create(&t, NULL, flusher, NULL)) {
         pthread_detach(t);
         um.flusher = true;
      }
   }
}

static void
user_remove(Device *d)
{
   for (uint32_t u = 0; u < um.user_count; u++)
      if (um.users[u] == d) {
         um.users[u] = um.users[--um.user_count];
         return;
      }
}

static VkDeviceMemory
import_into(Device *d, Pool *pool)
{
   for (uint32_t i = 0; i < pool->import_count; i++)
      if (pool->imports[i].device == d)
         return pool->imports[i].memory;
   int fd = dup(pool->fd);
   if (fd < 0)
      return VK_NULL_HANDLE;
   VkMemoryFdPropertiesKHR props = {.sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR};
   if (d->GetMemoryFdPropertiesKHR(d->device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, fd, &props) ||
       !props.memoryTypeBits) {
      close(fd);
      say(1, "pool %u: the card's device does not take its memory", pool->id);
      return VK_NULL_HANDLE;
   }
   /* The same kind of memory as the pool's, if this device has it. */
   const VkMemoryPropertyFlags want = pool->owner->memory.memoryTypes[pool->type].propertyFlags;
   uint32_t type = __builtin_ctz(props.memoryTypeBits);
   for (uint32_t t = 0; t < d->memory.memoryTypeCount; t++)
      if ((props.memoryTypeBits & (1u << t)) && d->memory.memoryTypes[t].propertyFlags == want) {
         type = t;
         break;
      }
   VkImportMemoryFdInfoKHR import = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      .fd = fd,
   };
   VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &import,
      .allocationSize = pool->size,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory memory = VK_NULL_HANDLE;
   VkResult r = d->AllocateMemory(d->device, &info, NULL, &memory);
   if (r) {
      close(fd);
      say(1, "pool %u: not imported into the card's device (%d)", pool->id, r);
      return VK_NULL_HANDLE;
   }
   pool->imports = realloc(pool->imports, (pool->import_count + 1) * sizeof(*pool->imports));
   pool->imports[pool->import_count++] = (Import){d, memory};
   um.counts[C_IMPORTS]++;
   return memory;
}

static uint64_t
page_entry(Pool *pool, uint64_t pool_page)
{
   return (uint64_t)pool->id << 32 | (pool_page + 1);
}

/* What the card should see at the 64 KiB page at `at`: 0 to leave it as it is. */
static uint64_t
page_wanted(uint64_t at)
{
   const uint64_t end = at + PAGE;
   Alias *best = NULL;
   uint64_t best_bytes = 0;
   int64_t best_base = 0;
   bool split = false;
   for (size_t i = alias_first(at); i < um.alias_count && um.aliases[i].start < end; i++) {
      Alias *a = &um.aliases[i];
      if (!a->card)
         continue;
      const uint64_t from = a->start > at ? a->start : at;
      const uint64_t to = a->start + a->size < end ? a->start + a->size : end;
      const int64_t base = (int64_t)a->offset - (int64_t)(a->start - at);
      if (best && (best->pool != a->pool || best_base != base))
         split = true;
      if (to - from > best_bytes) {
         best = a;
         best_bytes = to - from;
         best_base = base;
      }
   }
   if (!best)
      return 0;
   if (split)
      um.counts[C_SPLIT]++;
   if (best_base < 0 || (best_base & (PAGE - 1)) || (uint64_t)best_base + PAGE > best->pool->size) {
      um.counts[C_UNALIGNED]++;
      return 0;
   }
   return page_entry(best->pool, (uint64_t)best_base / PAGE);
}

typedef struct Bind {
   uint64_t at, size; /* title addresses */
   VkDeviceMemory memory;
   uint64_t offset;
} Bind;

typedef struct Binds {
   Bind *v;
   size_t count, cap;
} Binds;

static void
binds_add(Binds *b, uint64_t at, VkDeviceMemory memory, uint64_t offset)
{
   if (b->count) {
      Bind *last = &b->v[b->count - 1];
      if (last->at + last->size == at && last->memory == memory &&
          (memory == VK_NULL_HANDLE || last->offset + last->size == offset)) {
         last->size += PAGE;
         return;
      }
   }
   if (b->count == b->cap) {
      b->cap = b->cap ? b->cap * 2 : 256;
      b->v = realloc(b->v, b->cap * sizeof(*b->v));
   }
   b->v[b->count++] = (Bind){at, PAGE, memory, offset};
}

static int
range_order(const void *a, const void *b)
{
   const Range *x = a, *y = b;
   return x->start < y->start ? -1 : x->start > y->start;
}

static void
frees_collect(Device *d)
{
   uint32_t kept = 0;
   for (uint32_t i = 0; i < d->free_count; i++) {
      Free *f = &d->frees[i];
      bool done = true;
      for (uint32_t q = 0; q < f->queues && q < d->queue_count && done; q++) {
         uint64_t value = 0;
         d->GetSemaphoreCounterValue(d->device, d->queues[q].done, &value);
         done = value >= f->values[q];
      }
      if (done && f->unbound) {
         uint64_t value = 0;
         d->GetSemaphoreCounterValue(d->device, d->unbound, &value);
         done = value >= f->unbound;
      }
      if (done) {
         d->FreeMemory(d->device, f->memory, NULL);
         free(f->values);
      } else {
         d->frees[kept++] = *f;
      }
   }
   d->free_count = kept;
}

static void
send_binds_after(Device *d, const Window *windows, uint32_t window_count, Binds *b, uint64_t after_unbound)
{
   if (!b->count || !window_count)
      return;
   VkSparseBufferMemoryBindInfo *infos = calloc(window_count, sizeof(*infos));
   VkSparseMemoryBind *all = calloc(b->count * window_count, sizeof(*all));
   uint32_t info_count = 0;
   size_t n = 0;
   for (uint32_t w = 0; w < window_count; w++) {
      const Window *win = &windows[w];
      VkSparseMemoryBind *first = &all[n];
      uint32_t count = 0;
      for (size_t i = 0; i < b->count; i++) {
         const Bind *bind = &b->v[i];
         const uint64_t from = bind->at > win->start ? bind->at : win->start;
         const uint64_t to =
            bind->at + bind->size < win->start + win->size ? bind->at + bind->size : win->start + win->size;
         if (from >= to)
            continue;
         all[n++] = (VkSparseMemoryBind){
            .resourceOffset = from - win->start,
            .size = to - from,
            .memory = bind->memory,
            .memoryOffset = bind->memory ? bind->offset + (from - bind->at) : 0,
         };
         count++;
      }
      if (count)
         infos[info_count++] = (VkSparseBufferMemoryBindInfo){win->buffer, count, first};
   }
   if (info_count) {
      /* The binds leave in the order they were worked out (the queue's lock is
       * taken before um.lock is let go), and nothing waits on um.lock while the
       * driver takes them. */
      pthread_mutex_lock(&d->bind_lock);
      pthread_mutex_unlock(&um.lock);
      const uint64_t value = d->bound_value + 1;
      /* (what was bound there before is being taken off on the unbinds' queue) */
      const bool wait = after_unbound && d->unbound;
      __atomic_store_n(&d->bind_sent[value % BIND_TIMES], now_ns(), __ATOMIC_RELAXED);
      __atomic_store_n(&d->bind_pages[value % BIND_TIMES], (uint32_t)n, __ATOMIC_RELAXED);
      um.counts[C_RANGES] += n;
      VkTimelineSemaphoreSubmitInfo timeline = {
         .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
         .waitSemaphoreValueCount = wait ? 1 : 0,
         .pWaitSemaphoreValues = &after_unbound,
         .signalSemaphoreValueCount = 1,
         .pSignalSemaphoreValues = &value,
      };
      VkBindSparseInfo info = {
         .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
         .pNext = &timeline,
         .waitSemaphoreCount = wait ? 1 : 0,
         .pWaitSemaphores = &d->unbound,
         .bufferBindCount = info_count,
         .pBufferBinds = infos,
         .signalSemaphoreCount = 1,
         .pSignalSemaphores = &d->bound,
      };
      VkResult r = d->QueueBindSparse(d->bind_queue, 1, &info, VK_NULL_HANDLE);
      if (!r)
         d->bound_value = value;
      pthread_mutex_unlock(&d->bind_lock);
      pthread_mutex_lock(&um.lock);
      if (r)
         say(0, "the card's view of title memory not changed (%d)", r);
      um.counts[C_BIND_CALLS]++;
   }
   free(all);
   free(infos);
}

static void
send_binds_to(Device *d, const Window *windows, uint32_t window_count, Binds *b)
{
   send_binds_after(d, windows, window_count, b, 0);
}

/* Under um.lock, which it lets go while the driver takes the binds. */
static void
send_binds(Device *d, Binds *b)
{
   send_binds_to(d, d->windows, d->window_count, b);
}

/* The last bind value sent, once any send under way has gone. */
static uint64_t
bound_now(Device *d)
{
   pthread_mutex_lock(&d->bind_lock);
   const uint64_t v = d->bound_value;
   pthread_mutex_unlock(&d->bind_lock);
   return v;
}

/* Shows the card what changed since the last submission: under um.lock. */
static void
flush(Device *d)
{
   if (d->free_count)
      frees_collect(d);
   if (!d->dirty_count || !d->window_count || !d->table)
      return;
   const int64_t t0 = now_ns();
   qsort(d->dirty, d->dirty_count, sizeof(*d->dirty), range_order);
   Binds binds = {0};
   uint64_t done = 0, after_unbound = 0;
   for (uint32_t i = 0; i < d->dirty_count; i++) {
      uint64_t start = d->dirty[i].start & ~(PAGE - 1);
      uint64_t end = (d->dirty[i].end + PAGE - 1) & ~(PAGE - 1);
      if (start < done)
         start = done;
      if (start < um.space_start)
         start = um.space_start;
      if (end > um.space_end)
         end = um.space_end;
      for (uint64_t at = start; at < end; at += PAGE) {
         const uint64_t want = page_wanted(at);
         uint64_t *slot = &d->table[(at - um.space_start) / PAGE];
         if (!want || want == *slot)
            continue;
         if (*slot) {
            um.counts[C_REBINDS]++;
            Pool *old = map_get(&um.ids, *slot >> 32);
            if (old && !old->card)
               um.counts[C_REBINDS_RAM]++;
         }
         Pool *pool = map_get(&um.ids, want >> 32);
         VkDeviceMemory memory = pool ? import_into(d, pool) : VK_NULL_HANDLE;
         if (!memory)
            continue;
         if (d->unbinding) {
            uint32_t *u = &d->unbinding[(at - um.space_start) / PAGE];
            if (*u) {
               if (*u > after_unbound)
                  after_unbound = *u;
               *u = 0;
            }
         }
         *slot = want;
         binds_add(&binds, at, memory, ((want & 0xffffffffu) - 1) * PAGE);
         um.counts[C_BINDS]++;
      }
      if (end > done)
         done = end;
   }
   d->dirty_count = 0;
   send_binds_after(d, d->windows, d->window_count, &binds, after_unbound);
   free(binds.v);
   const uint64_t took = now_ns() - t0;
   um.counts[C_FLUSH_NS] += took;
   if (took > um.counts[C_FLUSH_MAX_NS])
      um.counts[C_FLUSH_MAX_NS] = took;
   stats();
}

static void *
flusher(void *unused)
{
   (void)unused;
   pthread_mutex_lock(&um.lock);
   for (;;) {
      while (!um.pending)
         pthread_cond_wait(&um.wake, &um.lock);
      /* A moment for the maps around this one, to bind them in one call. */
      pthread_mutex_unlock(&um.lock);
      usleep(300);
      pthread_mutex_lock(&um.lock);
      um.pending = false;
      for (uint32_t u = 0; u < um.user_count; u++)
         flush(um.users[u]);
   }
   return NULL;
}

/* Early unbinds: pages of title memory in RAM the title released at least
 * release_ms() ago and has not mapped since are taken off the card on a queue
 * of their own, after everything submitted until then (each queue's timeline),
 * so that what the title maps there next is a first bind for the driver
 * (0.024 ms a range) and not a rebind over RAM (0.17-0.23 ms, more under
 * load) that every submission after it waits for. Nothing waits for these
 * unbinds but a bind of the same page (send_binds_after) and the freeing of a
 * pool. The card no longer sees a page the title released, as on the console;
 * pages in card memory keep their binding (a rebind there costs 0.03 ms). */
enum { UNBIND_BATCH = 1024 };

static void
send_unbinds(Device *d, Binds *b, uint64_t value, const uint64_t *waits, const VkSemaphore *sems, uint32_t wait_count)
{
   VkSparseBufferMemoryBindInfo *infos = calloc(d->window_count ? d->window_count : 1, sizeof(*infos));
   VkSparseMemoryBind *all = calloc(b->count * (d->window_count ? d->window_count : 1), sizeof(*all));
   uint32_t info_count = 0;
   size_t n = 0;
   for (uint32_t w = 0; w < d->window_count; w++) {
      const Window *win = &d->windows[w];
      VkSparseMemoryBind *first = &all[n];
      uint32_t count = 0;
      for (size_t i = 0; i < b->count; i++) {
         const Bind *bind = &b->v[i];
         const uint64_t from = bind->at > win->start ? bind->at : win->start;
         const uint64_t to = bind->at + bind->size < win->start + win->size ? bind->at + bind->size : win->start + win->size;
         if (from >= to)
            continue;
         all[n++] = (VkSparseMemoryBind){.resourceOffset = from - win->start, .size = to - from};
         count++;
      }
      if (count)
         infos[info_count++] = (VkSparseBufferMemoryBindInfo){win->buffer, count, first};
   }
   VkTimelineSemaphoreSubmitInfo timeline = {
      .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
      .waitSemaphoreValueCount = wait_count,
      .pWaitSemaphoreValues = waits,
      .signalSemaphoreValueCount = 1,
      .pSignalSemaphoreValues = &value,
   };
   VkBindSparseInfo info = {
      .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
      .pNext = &timeline,
      .waitSemaphoreCount = wait_count,
      .pWaitSemaphores = sems,
      .bufferBindCount = info_count,
      .pBufferBinds = infos,
      .signalSemaphoreCount = 1,
      .pSignalSemaphores = &d->unbound,
   };
   VkResult r = d->QueueBindSparse(d->unbind_queue, 1, &info, VK_NULL_HANDLE);
   if (r)
      say(0, "released pages not taken off the card (%d)", r);
   um.counts[C_EARLY_RANGES] += n;
   free(all);
   free(infos);
}

/* Under um.lock, which it lets go while the driver takes the unbinds. */
static void
release_unbinds(void)
{
   if (!released || release_head == release_count)
      return;
   const int64_t now = release_clock();
   const int64_t grace = release_ms();
   for (uint32_t u = 0; u < um.user_count; u++) {
      Device *d = um.users[u];
      if (!d->unbind_queue || !d->table || !d->window_count)
         continue;
      if (!d->unbinding)
         d->unbinding = calloc((um.space_end - um.space_start) / PAGE, sizeof(*d->unbinding));
      if (!d->unbinding)
         continue;
   }
   Binds lists[16] = {{0}};
   uint64_t values[16] = {0};
   Device *devs[16] = {0};
   for (uint32_t u = 0; u < um.user_count && u < 16; u++)
      devs[u] = um.users[u];
   size_t at = release_head;
   uint64_t pages = 0;
   for (; at < release_count && pages < UNBIND_BATCH; at++) {
      const Release *r = &releases[at];
      if (now - (int64_t)r->ms < grace)
         break;
      for (uint64_t p = r->start & ~(PAGE - 1); p < r->end; p += PAGE) {
         uint32_t *rel = released_at(p);
         um.counts[C_EARLY_SEEN]++;
         /* released again since (a later entry has it) or mapped since */
         if (!rel || *rel != r->ms) {
            um.counts[C_EARLY_AGAIN]++;
            continue;
         }
         if (page_wanted(p)) {
            um.counts[C_EARLY_WANTED]++;
            continue;
         }
         const uint64_t idx = (p - um.space_start) / PAGE;
         for (uint32_t u = 0; u < um.user_count && u < 16; u++) {
            Device *d = um.users[u];
            if (!d->unbind_queue || !d->unbinding || !d->table)
               continue;
            if (!d->table[idx]) {
               um.counts[C_EARLY_UNBOUND]++;
               continue;
            }
            Pool *old = map_get(&um.ids, d->table[idx] >> 32);
            if (!old || old->card) {
               um.counts[C_EARLY_CARD]++;
               continue;
            }
            if (!values[u])
               values[u] = ++d->unbound_value;
            d->table[idx] = 0;
            d->unbinding[idx] = (uint32_t)values[u];
            binds_add(&lists[u], p, VK_NULL_HANDLE, 0);
            um.counts[C_EARLY_PAGES]++;
            pages++;
         }
      }
   }
   release_head = at;
   for (uint32_t u = 0; u < 16; u++) {
      Device *d = devs[u];
      bool live = false;
      for (uint32_t k = 0; k < um.user_count; k++)
         live |= um.users[k] == d;
      if (!values[u] || !live) {
         free(lists[u].v);
         continue;
      }
      /* after everything submitted until now, on every queue */
      uint64_t *waits = calloc(d->queue_count + 1, sizeof(*waits));
      VkSemaphore *sems = calloc(d->queue_count + 1, sizeof(*sems));
      uint32_t wait_count = 0;
      for (uint32_t q = 0; q < d->queue_count; q++) {
         if (!d->queues[q].value)
            continue;
         sems[wait_count] = d->queues[q].done;
         waits[wait_count++] = d->queues[q].value;
      }
      /* (and after the binds sent so far, which may still show these pages) */
      if (d->bound_value) {
         sems[wait_count] = d->bound;
         waits[wait_count++] = d->bound_value;
      }
      pthread_mutex_lock(&d->bind_lock);
      pthread_mutex_unlock(&um.lock);
      send_unbinds(d, &lists[u], values[u], waits, sems, wait_count);
      pthread_mutex_unlock(&d->bind_lock);
      pthread_mutex_lock(&um.lock);
      free(waits);
      free(sems);
      free(lists[u].v);
   }
}

static void *
unbinder(void *unused)
{
   (void)unused;
   for (;;) {
      usleep(50000);
      pthread_mutex_lock(&um.lock);
      release_unbinds();
      pthread_mutex_unlock(&um.lock);
   }
   return NULL;
}

/* The card stops seeing `pool` anywhere; its imports go once the card is done with them. */
static void
pool_unbind(Pool *pool)
{
   for (uint32_t u = 0; u < um.user_count; u++) {
      Device *d = um.users[u];
      if (!d->table)
         continue;
      Binds binds = {0};
      const uint64_t pages = (um.space_end - um.space_start) / PAGE;
      for (uint64_t p = 0; p < pages; p++) {
         if ((d->table[p] >> 32) == pool->id) {
            d->table[p] = 0;
            binds_add(&binds, um.space_start + p * PAGE, VK_NULL_HANDLE, 0);
            um.counts[C_UNBINDS]++;
         }
      }
      send_binds(d, &binds);
      free(binds.v);
   }
   for (uint32_t i = 0; i < pool->import_count; i++) {
      Device *d = pool->imports[i].device;
      if (d->free_count == d->free_cap) {
         d->free_cap = d->free_cap ? d->free_cap * 2 : 16;
         d->frees = realloc(d->frees, d->free_cap * sizeof(*d->frees));
      }
      Free f = {.memory = pool->imports[i].memory, .queues = d->queue_count, .unbound = d->unbound_value};
      f.values = calloc(d->queue_count ? d->queue_count : 1, sizeof(uint64_t));
      for (uint32_t q = 0; q < d->queue_count; q++)
         f.values[q] = d->queues[q].value;
      d->frees[d->free_count++] = f;
   }
   free(pool->imports);
   pool->imports = NULL;
   pool->import_count = 0;
}

static void
window_add(Device *d, VkBuffer buffer, uint64_t start, uint64_t size)
{
   if (!d->table) {
      const uint64_t pages = (um.space_end - um.space_start) / PAGE;
      d->table = mmap(NULL, pages * sizeof(uint64_t), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE,
                      -1, 0);
      if (d->table == MAP_FAILED) {
         d->table = NULL;
         return;
      }
   }
   if (d->window_count == d->window_cap) {
      d->window_cap = d->window_cap ? d->window_cap * 2 : 16;
      d->windows = realloc(d->windows, d->window_cap * sizeof(*d->windows));
   }
   d->windows[d->window_count++] = (Window){buffer, start, size};
   user_add(d);
   /* What the card already sees elsewhere goes into the new window too. */
   Binds binds = {0};
   const uint64_t first = (start - um.space_start) / PAGE;
   const uint64_t last = (start + size - um.space_start) / PAGE;
   for (uint64_t p = first; p < last; p++) {
      const uint64_t entry = d->table[p];
      if (!entry)
         continue;
      Pool *pool = map_get(&um.ids, entry >> 32);
      VkDeviceMemory memory = pool ? import_into(d, pool) : VK_NULL_HANDLE;
      if (memory)
         binds_add(&binds, um.space_start + p * PAGE, memory, ((entry & 0xffffffffu) - 1) * PAGE);
   }
   /* Only this window: the others already show these. */
   const Window added = d->windows[d->window_count - 1];
   send_binds_to(d, &added, 1, &binds);
   free(binds.v);
   dirty(start, start + size);
   say(2, "a window on title memory %#llx+%#llx", (unsigned long long)start, (unsigned long long)size);
}

static void
window_remove(Device *d, VkBuffer buffer)
{
   for (uint32_t w = 0; w < d->window_count; w++)
      if (d->windows[w].buffer == buffer) {
         d->windows[w] = d->windows[--d->window_count];
         return;
      }
}

/* ------------------------------------------------------------------------ */
/* Instance                                                                 */

static VkLayerInstanceCreateInfo *
instance_chain(const VkInstanceCreateInfo *info, VkLayerFunction func)
{
   for (VkLayerInstanceCreateInfo *c = (VkLayerInstanceCreateInfo *)info->pNext; c;
        c = (VkLayerInstanceCreateInfo *)c->pNext)
      if (c->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && c->function == func)
         return c;
   return NULL;
}

static VkLayerDeviceCreateInfo *
device_chain(const VkDeviceCreateInfo *info, VkLayerFunction func)
{
   for (VkLayerDeviceCreateInfo *c = (VkLayerDeviceCreateInfo *)info->pNext; c; c = (VkLayerDeviceCreateInfo *)c->pNext)
      if (c->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && c->function == func)
         return c;
   return NULL;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateInstance(const VkInstanceCreateInfo *info, const VkAllocationCallbacks *alloc, VkInstance *out)
{
   VkLayerInstanceCreateInfo *chain = instance_chain(info, VK_LAYER_LINK_INFO);
   if (!chain)
      return VK_ERROR_INITIALIZATION_FAILED;
   PFN_vkGetInstanceProcAddr gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
   PFN_vkCreateInstance create = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");
   chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;
   VkResult r = create(info, alloc, out);
   if (r)
      return r;
   Instance *i = calloc(1, sizeof(*i));
   i->instance = *out;
   i->gipa = gipa;
   i->DestroyInstance = (PFN_vkDestroyInstance)gipa(*out, "vkDestroyInstance");
   i->GetPhysicalDeviceMemoryProperties =
      (PFN_vkGetPhysicalDeviceMemoryProperties)gipa(*out, "vkGetPhysicalDeviceMemoryProperties");
   i->GetPhysicalDeviceMemoryProperties2 =
      (PFN_vkGetPhysicalDeviceMemoryProperties2)gipa(*out, "vkGetPhysicalDeviceMemoryProperties2");
   i->GetPhysicalDeviceQueueFamilyProperties =
      (PFN_vkGetPhysicalDeviceQueueFamilyProperties)gipa(*out, "vkGetPhysicalDeviceQueueFamilyProperties");
   i->GetPhysicalDeviceFeatures = (PFN_vkGetPhysicalDeviceFeatures)gipa(*out, "vkGetPhysicalDeviceFeatures");
   i->EnumerateDeviceExtensionProperties =
      (PFN_vkEnumerateDeviceExtensionProperties)gipa(*out, "vkEnumerateDeviceExtensionProperties");
   const VkApplicationInfo *app = info->pApplicationInfo;
   i->victory = app && app->pEngineName && !strcmp(app->pEngineName, "victory") && app->pApplicationName &&
                !strcmp(app->pApplicationName, "victory");
   say(2, "instance %p: app %s, engine %s%s", (void *)*out, app && app->pApplicationName ? app->pApplicationName : "-",
       app && app->pEngineName ? app->pEngineName : "-", i->victory ? " (title memory)" : "");
   pthread_mutex_lock(&objects_lock);
   map_put(&instances, (uint64_t)(uintptr_t)key(*out), i);
   pthread_mutex_unlock(&objects_lock);
   /* Physical devices are learnt as devices are made (their dispatch is the instance's). */
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
layer_DestroyInstance(VkInstance instance, const VkAllocationCallbacks *alloc)
{
   pthread_mutex_lock(&objects_lock);
   Instance *i = map_take(&instances, (uint64_t)(uintptr_t)key(instance));
   pthread_mutex_unlock(&objects_lock);
   if (!i)
      return;
   i->DestroyInstance(instance, alloc);
   free(i);
}

/* ------------------------------------------------------------------------ */
/* Device                                                                   */

static bool
has_extension(const char *const *names, uint32_t count, const char *name)
{
   for (uint32_t i = 0; i < count; i++)
      if (!strcmp(names[i], name))
         return true;
   return false;
}

static bool
supports_extension(Instance *i, VkPhysicalDevice physical, const char *name)
{
   uint32_t count = 0;
   i->EnumerateDeviceExtensionProperties(physical, NULL, &count, NULL);
   VkExtensionProperties *props = calloc(count, sizeof(*props));
   i->EnumerateDeviceExtensionProperties(physical, NULL, &count, props);
   bool found = false;
   for (uint32_t e = 0; e < count && !found; e++)
      found = !strcmp(props[e].extensionName, name);
   free(props);
   return found;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateDevice(VkPhysicalDevice physical, const VkDeviceCreateInfo *info, const VkAllocationCallbacks *alloc,
                   VkDevice *out)
{
   Instance *inst = instance_of(physical);
   VkLayerDeviceCreateInfo *chain = device_chain(info, VK_LAYER_LINK_INFO);
   VkLayerDeviceCreateInfo *loader = device_chain(info, VK_LOADER_DATA_CALLBACK);
   if (!inst || !chain)
      return VK_ERROR_INITIALIZATION_FAILED;
   PFN_vkGetInstanceProcAddr gipa = chain->u.pLayerInfo->pfnNextGetInstanceProcAddr;
   PFN_vkGetDeviceProcAddr gdpa = chain->u.pLayerInfo->pfnNextGetDeviceProcAddr;
   PFN_vkCreateDevice create = (PFN_vkCreateDevice)gipa(inst->instance, "vkCreateDevice");
   chain->u.pLayerInfo = chain->u.pLayerInfo->pNext;

   VkPhysicalDeviceProperties props;
   PFN_vkGetPhysicalDeviceProperties get_props =
      (PFN_vkGetPhysicalDeviceProperties)gipa(inst->instance, "vkGetPhysicalDeviceProperties");
   get_props(physical, &props);
   const bool nvidia = props.vendorID == 0x10de;
   const bool um_device = inst->victory;

   /* What the layer needs of the device: dma-buf memory on both; on a card
    * device, sparse buffers, timeline semaphores and a queue of its own. */
   VkDeviceCreateInfo patched = *info;
   const char **names = calloc(info->enabledExtensionCount + 2, sizeof(char *));
   memcpy(names, info->ppEnabledExtensionNames, info->enabledExtensionCount * sizeof(char *));
   uint32_t name_count = info->enabledExtensionCount;
   const char *wanted[] = {"VK_KHR_external_memory_fd", "VK_EXT_external_memory_dma_buf"};
   bool dma_buf = nvidia;
   for (int e = 0; e < 2; e++) {
      if (has_extension(names, name_count, wanted[e]))
         continue;
      if (supports_extension(inst, physical, wanted[e]))
         names[name_count++] = wanted[e];
      else
         dma_buf = false;
   }
   patched.enabledExtensionCount = name_count;
   patched.ppEnabledExtensionNames = names;

   bool card = nvidia && dma_buf && !um_device;
   uint32_t family = UINT32_MAX, index = 0, extra = 0;
   VkDeviceQueueCreateInfo *queues = NULL;
   float *priorities = NULL;
   VkPhysicalDeviceFeatures2 *features2 = NULL;
   VkPhysicalDeviceFeatures saved_features = {0}, *features = NULL;
   VkPhysicalDeviceVulkan12Features *v12 = NULL;
   VkPhysicalDeviceTimelineSemaphoreFeatures *timeline = NULL;
   VkBool32 saved_timeline = VK_FALSE;
   if (card) {
      VkPhysicalDeviceFeatures supported;
      inst->GetPhysicalDeviceFeatures(physical, &supported);
      uint32_t family_count = 0;
      inst->GetPhysicalDeviceQueueFamilyProperties(physical, &family_count, NULL);
      VkQueueFamilyProperties *families = calloc(family_count, sizeof(*families));
      inst->GetPhysicalDeviceQueueFamilyProperties(physical, &family_count, families);
      /* The binds' own queue: of the first family with sparse binding (on
       * NVIDIA the graphics one), or of the one VICTORY_UM_BIND_FAMILY=<n>
       * names. (Measured on an RTX 4070, driver 615: binds of the compute
       * family came out as late, up to 4.8 s after their sending, and with
       * the transfer family's queue every window was bound whole.) */
      const char *forced = getenv("VICTORY_UM_BIND_FAMILY");
      int best = 99;
      for (uint32_t f = 0; f < family_count; f++) {
         const VkQueueFlags flags = families[f].queueFlags;
         if (!(flags & VK_QUEUE_SPARSE_BINDING_BIT))
            continue;
         int rank = (int)f;
         if (forced && *forced)
            rank = (uint32_t)atoi(forced) == f ? -1 : 99;
         if (rank < best) {
            best = rank;
            family = f;
         }
      }
      if (family != UINT32_MAX)
         say(1, "binds go on a queue of family %u (flags %#x)", family, families[family].queueFlags);
      card = family != UINT32_MAX && supported.sparseBinding && supported.sparseResidencyBuffer &&
             supported.sparseResidencyAliased;
      if (card) {
         queues = calloc(info->queueCreateInfoCount + 1, sizeof(*queues));
         memcpy(queues, info->pQueueCreateInfos, info->queueCreateInfoCount * sizeof(*queues));
         uint32_t count = info->queueCreateInfoCount;
         uint32_t q;
         for (q = 0; q < count; q++)
            if (queues[q].queueFamilyIndex == family)
               break;
         /* Two of the layer's own where the family has them: the binds, and the
          * early unbinds of released pages (release_unbinds). */
         if (q < count) {
            if (queues[q].queueCount < families[family].queueCount) {
               index = queues[q].queueCount;
               extra = families[family].queueCount - index >= 2 ? 2 : 1;
               priorities = calloc(index + extra, sizeof(float));
               memcpy(priorities, queues[q].pQueuePriorities, index * sizeof(float));
               for (uint32_t k = 0; k < extra; k++)
                  priorities[index + k] = 1.0f;
               queues[q].queueCount = index + extra;
               queues[q].pQueuePriorities = priorities;
            } else {
               card = false;
            }
         } else {
            static const float ones[2] = {1.0f, 1.0f};
            extra = families[family].queueCount >= 2 ? 2 : 1;
            queues[count++] = (VkDeviceQueueCreateInfo){
               .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
               .queueFamilyIndex = family,
               .queueCount = extra,
               .pQueuePriorities = ones,
            };
            index = 0;
         }
         patched.queueCreateInfoCount = count;
         patched.pQueueCreateInfos = queues;
      }
      free(families);
      if (card) {
         /* Turned on for the call and put back after: the structures are the caller's. */
         for (VkBaseOutStructure *s = (VkBaseOutStructure *)info->pNext; s; s = s->pNext) {
            if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2)
               features2 = (VkPhysicalDeviceFeatures2 *)s;
            else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
               v12 = (VkPhysicalDeviceVulkan12Features *)s;
            else if (s->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES)
               timeline = (VkPhysicalDeviceTimelineSemaphoreFeatures *)s;
         }
         features = features2 ? &features2->features : (VkPhysicalDeviceFeatures *)info->pEnabledFeatures;
         if (features) {
            saved_features = *features;
            features->sparseBinding = features->sparseResidencyBuffer = features->sparseResidencyAliased = VK_TRUE;
         } else {
            static VkPhysicalDeviceFeatures sparse;
            sparse.sparseBinding = sparse.sparseResidencyBuffer = sparse.sparseResidencyAliased = VK_TRUE;
            patched.pEnabledFeatures = &sparse;
         }
         if (v12) {
            saved_timeline = v12->timelineSemaphore;
            v12->timelineSemaphore = VK_TRUE;
         } else if (timeline) {
            saved_timeline = timeline->timelineSemaphore;
            timeline->timelineSemaphore = VK_TRUE;
         } else {
            card = false; /* vkd3d-proton always asks for timeline semaphores */
         }
      }
   }

   VkResult r = create(physical, &patched, alloc, out);
   if (features)
      *features = saved_features;
   if (v12)
      v12->timelineSemaphore = saved_timeline;
   else if (timeline)
      timeline->timelineSemaphore = saved_timeline;
   free(queues);
   free(priorities);
   if (r) {
      free(names);
      return r;
   }

   Device *d = calloc(1, sizeof(*d));
   d->device = *out;
   d->instance = inst;
   d->physical = physical;
   d->um = um_device && nvidia && dma_buf;
   d->gdpa = gdpa;
   d->set_loader_data = loader ? loader->u.pfnSetDeviceLoaderData : NULL;
   inst->GetPhysicalDeviceMemoryProperties(physical, &d->memory);
   pthread_mutex_init(&d->bind_lock, NULL);
   if (nvidia && !d->um) {
      pthread_mutex_lock(&objects_lock);
      if (!watched)
         watched = d;
      pthread_mutex_unlock(&objects_lock);
   }
#define F(name) d->name = (PFN_vk##name)gdpa(*out, "vk" #name)
   F(DestroyDevice);
   F(GetDeviceQueue);
   F(AllocateMemory);
   F(FreeMemory);
   F(MapMemory);
   F(UnmapMemory);
   F(MapMemory2);
   F(UnmapMemory2);
   F(GetMemoryFdKHR);
   F(GetMemoryFdPropertiesKHR);
   F(GetMemoryHostPointerPropertiesEXT);
   F(CreateBuffer);
   F(DestroyBuffer);
   F(GetBufferMemoryRequirements);
   F(GetBufferMemoryRequirements2);
   F(BindBufferMemory);
   F(BindBufferMemory2);
   F(QueueSubmit);
   F(QueueSubmit2);
   F(QueueBindSparse);
   F(QueueWaitIdle);
   F(CreateSemaphore);
   F(DestroySemaphore);
   F(GetSemaphoreCounterValue);
   F(WaitSemaphores);
   F(GetDeviceMemoryCommitment);
   F(CreatePipelineCache);
   F(GetPipelineCacheData);
   F(DestroyPipelineCache);
   F(DestroyPipeline);
   F(CreateComputePipelines);
   F(CreateGraphicsPipelines);
   F(CreateShaderModule);
#undef F
   {
      const char *dir = getenv("VICTORY_UM_PIPEDUMP");
      pthread_mutex_lock(&pipes_lock);
      if (dir && !pipedump) {
         char path[4096];
         snprintf(path, sizeof(path), "%s/pipes-%d.txt", dir, (int)getpid());
         pipedump = fopen(path, "w");
      }
      if (pipedump) {
         fprintf(pipedump, "D um%d card%d api%x drv%x exts", um_device, card, props.apiVersion, props.driverVersion);
         for (uint32_t e = 0; e < name_count; e++)
            fprintf(pipedump, " %s", names[e]);
         fprintf(pipedump, " | features");
         for (const VkBaseInStructure *c = info->pNext; c; c = c->pNext) {
            size_t size = 0;
            switch ((int)c->sType) {
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: size = sizeof(VkPhysicalDeviceFeatures2); break;
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: size = sizeof(VkPhysicalDeviceVulkan11Features); break;
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: size = sizeof(VkPhysicalDeviceVulkan12Features); break;
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: size = sizeof(VkPhysicalDeviceVulkan13Features); break;
            case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES: size = sizeof(VkPhysicalDeviceVulkan14Features); break;
            default: break;
            }
            const size_t skip = sizeof(VkBaseInStructure);
            fprintf(pipedump, " %u:%016llx", (unsigned)c->sType,
                    size ? (unsigned long long)fnv(0xcbf29ce484222325ull, (const char *)c + skip, size - skip) : 0ull);
            if (size) { /* the features themselves, a digit each */
               fputc('=', pipedump);
               for (const VkBool32 *b = (const VkBool32 *)((const char *)c + skip);
                    (const char *)b < (const char *)c + size; b++)
                  fputc(*b > 9 ? '+' : '0' + (int)*b, pipedump);
            }
         }
         fputc('\n', pipedump);
         fflush(pipedump);
      }
      pthread_mutex_unlock(&pipes_lock);
   }
   free(names);
   if (!d->MapMemory2)
      d->MapMemory2 = (PFN_vkMapMemory2)gdpa(*out, "vkMapMemory2KHR");
   if (!d->UnmapMemory2)
      d->UnmapMemory2 = (PFN_vkUnmapMemory2)gdpa(*out, "vkUnmapMemory2KHR");
   if (!d->QueueSubmit2)
      d->QueueSubmit2 = (PFN_vkQueueSubmit2)gdpa(*out, "vkQueueSubmit2KHR");
   if (!d->GetBufferMemoryRequirements2)
      d->GetBufferMemoryRequirements2 =
         (PFN_vkGetBufferMemoryRequirements2)gdpa(*out, "vkGetBufferMemoryRequirements2KHR");
   if (!d->BindBufferMemory2)
      d->BindBufferMemory2 = (PFN_vkBindBufferMemory2)gdpa(*out, "vkBindBufferMemory2KHR");
   if (!d->GetSemaphoreCounterValue)
      d->GetSemaphoreCounterValue = (PFN_vkGetSemaphoreCounterValue)gdpa(*out, "vkGetSemaphoreCounterValueKHR");
   say(2, "device %p: below the layer MapMemory2 %s, QueueSubmit2 %s, BindBufferMemory2 %s, "
       "GetBufferMemoryRequirements2 %s, GetSemaphoreCounterValue %s",
       (void *)*out, d->MapMemory2 ? "yes" : "NO", d->QueueSubmit2 ? "yes" : "NO", d->BindBufferMemory2 ? "yes" : "NO",
       d->GetBufferMemoryRequirements2 ? "yes" : "NO", d->GetSemaphoreCounterValue ? "yes" : "NO");

   if (card) {
      d->bind_family = family;
      d->GetDeviceQueue(*out, family, index, &d->bind_queue);
      if (d->set_loader_data)
         d->set_loader_data(*out, d->bind_queue);
      VkSemaphoreTypeCreateInfo type = {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
         .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
      };
      VkSemaphoreCreateInfo sem = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &type};
      if (d->CreateSemaphore(*out, &sem, NULL, &d->bound))
         d->bind_queue = VK_NULL_HANDLE;
      if (d->bind_queue && extra >= 2 && release_ms() > 0) {
         d->GetDeviceQueue(*out, family, index + 1, &d->unbind_queue);
         if (d->set_loader_data)
            d->set_loader_data(*out, d->unbind_queue);
         if (d->CreateSemaphore(*out, &sem, NULL, &d->unbound))
            d->unbind_queue = VK_NULL_HANDLE;
      }
   }
   {
      char uuid[33];
      for (int k = 0; k < 16; k++)
         snprintf(uuid + 2 * k, 3, "%02x", props.pipelineCacheUUID[k]);
      say(1, "device %p: pipeline cache %s", (void *)*out, uuid);
   }
   say(2, "device %p: %s%s", (void *)*out, d->um ? "title memory pools" : "",
       d->bind_queue ? "opens title memory (queue of its own)" : "");
   pthread_mutex_lock(&objects_lock);
   map_put(&devices, (uint64_t)(uintptr_t)key(*out), d);
   pthread_mutex_unlock(&objects_lock);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
layer_DestroyDevice(VkDevice device, const VkAllocationCallbacks *alloc)
{
   pthread_mutex_lock(&objects_lock);
   Device *d = map_take(&devices, (uint64_t)(uintptr_t)key(device));
   if (watched == d)
      watched = NULL;
   pthread_mutex_unlock(&objects_lock);
   if (!d)
      return;
   pthread_mutex_lock(&um.lock);
   user_remove(d);
   if (d->bind_queue)
      d->QueueWaitIdle(d->bind_queue);
   if (d->unbind_queue) {
      /* (an early unbind being sent goes first: it waits on the queues' timelines) */
      pthread_mutex_lock(&d->bind_lock);
      pthread_mutex_unlock(&d->bind_lock);
      d->QueueWaitIdle(d->unbind_queue);
   }
   for (uint32_t i = 0; i < d->free_count; i++) {
      d->FreeMemory(device, d->frees[i].memory, NULL);
      free(d->frees[i].values);
   }
   /* Imports of pools into this device go with it. */
   for (size_t s = 0; s < um.pools.cap; s++) {
      if (um.pools.keys[s] == EMPTY || um.pools.keys[s] == TOMB)
         continue;
      Pool *p = um.pools.values[s];
      for (uint32_t i = 0; i < p->import_count; i++)
         if (p->imports[i].device == d) {
            d->FreeMemory(device, p->imports[i].memory, NULL);
            p->imports[i] = p->imports[--p->import_count];
            break;
         }
   }
   pthread_mutex_unlock(&um.lock);
   for (uint32_t q = 0; q < d->queue_count; q++)
      d->DestroySemaphore(device, d->queues[q].done, NULL);
   if (d->bound)
      d->DestroySemaphore(device, d->bound, NULL);
   if (d->unbound)
      d->DestroySemaphore(device, d->unbound, NULL);
   d->DestroyDevice(device, alloc);
   if (d->table)
      munmap(d->table, (um.space_end - um.space_start) / PAGE * sizeof(uint64_t));
   free(d->queues);
   free(d->windows);
   free(d->dirty);
   free(d->frees);
   free(d->buffers.keys);
   free(d->buffers.values);
   free(d);
}

/* ------------------------------------------------------------------------ */
/* Memory                                                                   */

static const void *
find(const void *chain, VkStructureType type)
{
   for (const VkBaseInStructure *s = chain; s; s = s->pNext)
      if (s->sType == type)
         return s;
   return NULL;
}

static bool
in_space(uint64_t at, uint64_t size)
{
   return um.space_end && at >= um.space_start && at + size <= um.space_end && at + size > at;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_AllocateMemory(VkDevice device, const VkMemoryAllocateInfo *info, const VkAllocationCallbacks *alloc,
                     VkDeviceMemory *out)
{
   Device *d = device_of(device);
   const VkImportMemoryHostPointerInfoEXT *host = find(info->pNext, VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT);

   if (host && d->bind_queue) {
      pthread_mutex_lock(&um.lock);
      const bool mirror = in_space((uintptr_t)host->pHostPointer, info->allocationSize);
      pthread_mutex_unlock(&um.lock);
      if (mirror) {
         /* The title's addresses opened on the card: no memory, a window. */
         Mirror *m = calloc(1, sizeof(*m));
         m->magic = MIRROR_MAGIC;
         m->start = (uintptr_t)host->pHostPointer;
         m->size = info->allocationSize;
         m->device = d;
         pthread_mutex_lock(&um.lock);
         map_put(&um.mirrors, (uint64_t)(uintptr_t)m, m);
         pthread_mutex_unlock(&um.lock);
         *out = (VkDeviceMemory)(uintptr_t)m;
         say(2, "title memory %#llx+%#llx opened on the card", (unsigned long long)m->start,
             (unsigned long long)m->size);
         return VK_SUCCESS;
      }
   }

   if (!d->um) {
      VkResult r = d->AllocateMemory(device, info, alloc, out);
      if (r == VK_SUCCESS) {
         const VkMemoryDedicatedAllocateInfo *dedicated =
            find(info->pNext, VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO);
         const int kind = host || find(info->pNext, VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR) ? K_IMPORT
                          : dedicated && dedicated->image                                         ? K_IMAGE
                          : dedicated && dedicated->buffer                                        ? K_BUFFER
                                                                                                  : K_OTHER;
         held_add(d, info, *out, kind);
      }
      return r;
   }

   /* A pool of title memory: exportable as a dma-buf. */
   VkMemoryAllocateInfo patched = *info;
   VkExportMemoryAllocateInfo export = {
      .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT | VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
   };
   VkExportMemoryAllocateInfo *existing =
      (VkExportMemoryAllocateInfo *)find(info->pNext, VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO);
   VkExternalMemoryHandleTypeFlags saved = 0;
   if (existing) {
      /* Wine may export it too (a win32 handle is an opaque fd underneath). */
      saved = existing->handleTypes;
      existing->handleTypes |=
         VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT | VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
   } else {
      export.pNext = info->pNext;
      patched.pNext = &export;
   }
   VkResult r = d->AllocateMemory(device, &patched, alloc, out);
   if (existing)
      existing->handleTypes = saved;
   if (r)
      return r;
   held_add(d, info, *out, K_TITLE);
   VkMemoryGetFdInfoKHR get = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
      .memory = *out,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   int fd = -1;
   if (d->GetMemoryFdKHR(device, &get, &fd)) {
      say(0, "a pool of title memory is not exportable");
      return VK_SUCCESS;
   }
   Pool *p = calloc(1, sizeof(*p));
   p->owner = d;
   p->memory = *out;
   p->size = info->allocationSize;
   p->fd = fd;
   p->type = info->memoryTypeIndex;
   p->card = (d->memory.memoryTypes[p->type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
   pthread_mutex_lock(&um.lock);
   p->id = um.next_id++;
   map_put(&um.pools, (uint64_t)*out, p);
   map_put(&um.ids, p->id, p);
   pthread_mutex_unlock(&um.lock);
   say(3, "pool %u: %llu KiB of type %u", p->id, (unsigned long long)(p->size >> 10), p->type);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
layer_FreeMemory(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks *alloc)
{
   Device *d = device_of(device);
   if (!memory)
      return;
   held_drop(memory);
   pthread_mutex_lock(&um.lock);
   Mirror *m = map_take(&um.mirrors, (uint64_t)memory);
   if (m) {
      pthread_mutex_unlock(&um.lock);
      free(m);
      return;
   }
   Pool *p = map_take(&um.pools, (uint64_t)memory);
   if (p) {
      map_take(&um.ids, p->id);
      /* As RADV does when a BO goes: its aliases go, and the card stops seeing it. */
      for (size_t i = 0; i < um.alias_count;) {
         if (um.aliases[i].pool == p) {
            const uint64_t start = um.aliases[i].start, end = start + um.aliases[i].size;
            alias_drop(start, end, true);
            i = alias_first(start);
         } else {
            i++;
         }
      }
      pool_unbind(p);
      um.counts[C_FREES]++;
   }
   pthread_mutex_unlock(&um.lock);
   if (p) {
      /* (Its aliases went above, and their slots with them.) */
      for (uint32_t i = 0; i < p->slot_count; i++) {
         d->FreeMemory(device, p->slots[i]->memory, NULL);
         free(p->slots[i]);
      }
      free(p->slots);
      close(p->fd);
      free(p);
   }
   d->FreeMemory(device, memory, alloc);
}

static VkResult
alias_call(Device *d, VkDeviceMemory memory, uint64_t offset, uint64_t size, const AliasInfo *alias, void **data)
{
   const uint64_t at = (uintptr_t)alias->pAddress;
   VkResult r;
   pthread_mutex_lock(&um.lock);
   if (alias->protection & ALIAS_SPACE) {
      if (!size || ((size | at) & (SMALL - 1)) || (um.space_end && (um.space_start != at || um.space_end != at + size)))
         r = VK_ERROR_MEMORY_MAP_FAILED;
      else {
         um.space_start = at;
         um.space_end = at + size;
         r = VK_SUCCESS;
         say(1, "title space %#llx-%#llx", (unsigned long long)at, (unsigned long long)(at + size));
      }
   } else if (alias->protection & ALIAS_REVEAL) {
      r = alias_reveal(at, size);
   } else {
      Pool *p = map_get(&um.pools, (uint64_t)memory);
      if (!p) {
         r = VK_ERROR_MEMORY_MAP_FAILED;
      } else {
         if (size == VK_WHOLE_SIZE)
            size = p->size - offset;
         r = alias_map(d, p, offset, size, at, alias->protection);
      }
   }
   pthread_mutex_unlock(&um.lock);
   if (data && r == VK_SUCCESS)
      *data = alias->pAddress;
   return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_MapMemory2(VkDevice device, const VkMemoryMapInfo *info, void **data)
{
   Device *d = device_of(device);
   const AliasInfo *alias = find(info->pNext, STYPE_MEMORY_ALIAS_INFO);
   if (alias && d->um)
      return alias_call(d, info->memory, info->offset, info->size, alias, data);
   pthread_mutex_lock(&um.lock);
   Mirror *m = map_get(&um.mirrors, (uint64_t)info->memory);
   pthread_mutex_unlock(&um.lock);
   if (m) {
      *data = (void *)(uintptr_t)(m->start + info->offset);
      return VK_SUCCESS;
   }
   if (d->MapMemory2)
      return d->MapMemory2(device, info, data);
   /* A loader older than Vulkan 1.4 may give the layer below no vkMapMemory2. */
   if (info->flags)
      return VK_ERROR_MEMORY_MAP_FAILED;
   return d->MapMemory(device, info->memory, info->offset, info->size, 0, data);
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_UnmapMemory2(VkDevice device, const VkMemoryUnmapInfo *info)
{
   Device *d = device_of(device);
   const AliasInfo *alias = find(info->pNext, STYPE_MEMORY_ALIAS_INFO);
   if (alias && d->um) {
      pthread_mutex_lock(&um.lock);
      VkResult r = alias_unmap((uintptr_t)alias->pAddress, alias->size);
      pthread_mutex_unlock(&um.lock);
      return r;
   }
   pthread_mutex_lock(&um.lock);
   Mirror *m = map_get(&um.mirrors, (uint64_t)info->memory);
   pthread_mutex_unlock(&um.lock);
   if (m)
      return VK_SUCCESS;
   if (d->UnmapMemory2)
      return d->UnmapMemory2(device, info);
   d->UnmapMemory(device, info->memory);
   return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_MapMemory(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size,
                VkMemoryMapFlags flags, void **data)
{
   Device *d = device_of(device);
   pthread_mutex_lock(&um.lock);
   Mirror *m = map_get(&um.mirrors, (uint64_t)memory);
   pthread_mutex_unlock(&um.lock);
   if (m) {
      *data = (void *)(uintptr_t)(m->start + offset);
      return VK_SUCCESS;
   }
   return d->MapMemory(device, memory, offset, size, flags, data);
}

static VKAPI_ATTR void VKAPI_CALL
layer_UnmapMemory(VkDevice device, VkDeviceMemory memory)
{
   Device *d = device_of(device);
   pthread_mutex_lock(&um.lock);
   Mirror *m = map_get(&um.mirrors, (uint64_t)memory);
   pthread_mutex_unlock(&um.lock);
   if (!m)
      d->UnmapMemory(device, memory);
}

static VKAPI_ATTR void VKAPI_CALL
layer_GetDeviceMemoryCommitment(VkDevice device, VkDeviceMemory memory, VkDeviceSize *committed)
{
   Device *d = device_of(device);
   pthread_mutex_lock(&um.lock);
   Mirror *m = map_get(&um.mirrors, (uint64_t)memory);
   pthread_mutex_unlock(&um.lock);
   if (m)
      *committed = 0;
   else
      d->GetDeviceMemoryCommitment(device, memory, committed);
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_GetMemoryHostPointerPropertiesEXT(VkDevice device, VkExternalMemoryHandleTypeFlagBits type, const void *pointer,
                                        VkMemoryHostPointerPropertiesEXT *props)
{
   Device *d = device_of(device);
   pthread_mutex_lock(&um.lock);
   const bool mirror = d->bind_queue && in_space((uintptr_t)pointer, 1);
   pthread_mutex_unlock(&um.lock);
   if (mirror) {
      props->memoryTypeBits = 0;
      for (uint32_t t = 0; t < d->memory.memoryTypeCount; t++)
         if (d->memory.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
            props->memoryTypeBits |= 1u << t;
      return VK_SUCCESS;
   }
   return d->GetMemoryHostPointerPropertiesEXT(device, type, pointer, props);
}

/* ------------------------------------------------------------------------ */
/* Buffers over host memory become sparse                                   */

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateBuffer(VkDevice device, const VkBufferCreateInfo *info, const VkAllocationCallbacks *alloc,
                   VkBuffer *out)
{
   Device *d = device_of(device);
   const VkExternalMemoryBufferCreateInfo *external =
      find(info->pNext, VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO);
   if (d->bind_queue && (external || info->size >= (1ull << 30)))
      say(3, "buffer of %#llx bytes, flags %#x, external %#x", (unsigned long long)info->size, info->flags,
          external ? external->handleTypes : 0);
   /* Wine's winevulkan takes the host-allocation handle type off the buffer
    * vkd3d-proton makes for a heap opened on an address, so the windows on title
    * memory (crate::um opens 3.75 GiB at a time) are known by their size. Any
    * buffer this large is made sparse; one bound to real memory is bound whole. */
   const bool host = external && (external->handleTypes & VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT);
   if (!d->bind_queue || !(host || info->size >= SPARSE_AT_LEAST) ||
       (info->flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT) || (info->size & (PAGE - 1)))
      return d->CreateBuffer(device, info, alloc, out);
   /* Its memory may be title memory: a buffer whose pages the layer binds. The
    * external-memory structure goes, the rest of the chain stays. */
   VkBufferCreateInfo patched = *info;
   patched.flags |=
      VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT | VK_BUFFER_CREATE_SPARSE_ALIASED_BIT;
   const VkBaseInStructure *rest[16];
   uint32_t n = 0;
   for (const VkBaseInStructure *s = info->pNext; s && n < 16; s = s->pNext)
      if (s->sType != VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO)
         rest[n++] = s;
   /* Relinked through copies of the structures we know the size of. */
   VkBufferUsageFlags2CreateInfo usage2;
   VkBufferDeviceAddressCreateInfoEXT address;
   VkBufferOpaqueCaptureAddressCreateInfo capture;
   const VkBaseInStructure *head = NULL;
   VkBaseInStructure *tail = NULL;
   bool unknown = false;
   for (uint32_t i = 0; i < n; i++) {
      VkBaseInStructure *copy;
      switch (rest[i]->sType) {
      case VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO:
         usage2 = *(const VkBufferUsageFlags2CreateInfo *)rest[i];
         copy = (VkBaseInStructure *)&usage2;
         break;
      case VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_CREATE_INFO_EXT:
         address = *(const VkBufferDeviceAddressCreateInfoEXT *)rest[i];
         copy = (VkBaseInStructure *)&address;
         break;
      case VK_STRUCTURE_TYPE_BUFFER_OPAQUE_CAPTURE_ADDRESS_CREATE_INFO:
         capture = *(const VkBufferOpaqueCaptureAddressCreateInfo *)rest[i];
         copy = (VkBaseInStructure *)&capture;
         break;
      default:
         unknown = true;
         copy = NULL;
      }
      if (!copy)
         continue;
      copy->pNext = NULL;
      if (tail)
         tail->pNext = copy;
      else
         head = copy;
      tail = copy;
   }
   if (unknown)
      say(1, "a buffer over host memory carries a structure the layer drops");
   patched.pNext = head;
   VkResult r = d->CreateBuffer(device, &patched, alloc, out);
   if (r) {
      say(1, "a sparse buffer over host memory not made (%d); the plain one is", r);
      return d->CreateBuffer(device, info, alloc, out);
   }
   pthread_mutex_lock(&um.lock);
   map_put(&d->buffers, (uint64_t)*out, (void *)(uintptr_t)(info->size + 1));
   pthread_mutex_unlock(&um.lock);
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
layer_DestroyBuffer(VkDevice device, VkBuffer buffer, const VkAllocationCallbacks *alloc)
{
   Device *d = device_of(device);
   if (buffer && d->bind_queue) {
      pthread_mutex_lock(&um.lock);
      if (map_take(&d->buffers, (uint64_t)buffer))
         window_remove(d, buffer);
      pthread_mutex_unlock(&um.lock);
   }
   d->DestroyBuffer(device, buffer, alloc);
}

static bool
converted(Device *d, VkBuffer buffer)
{
   if (!d->bind_queue)
      return false;
   pthread_mutex_lock(&um.lock);
   bool found = map_get(&d->buffers, (uint64_t)buffer) != NULL;
   pthread_mutex_unlock(&um.lock);
   return found;
}

static uint32_t
all_types(Device *d)
{
   return (1u << d->memory.memoryTypeCount) - 1;
}

static VKAPI_ATTR void VKAPI_CALL
layer_GetBufferMemoryRequirements(VkDevice device, VkBuffer buffer, VkMemoryRequirements *req)
{
   Device *d = device_of(device);
   d->GetBufferMemoryRequirements(device, buffer, req);
   if (converted(d, buffer))
      req->memoryTypeBits = all_types(d);
}

static VKAPI_ATTR void VKAPI_CALL
layer_GetBufferMemoryRequirements2(VkDevice device, const VkBufferMemoryRequirementsInfo2 *info,
                                   VkMemoryRequirements2 *req)
{
   Device *d = device_of(device);
   d->GetBufferMemoryRequirements2(device, info, req);
   if (converted(d, info->buffer))
      req->memoryRequirements.memoryTypeBits = all_types(d);
}

/* Binds a converted buffer whole to real memory, as vkBindBufferMemory would. */
static VkResult
bind_whole(Device *d, VkBuffer buffer, uint64_t size, VkDeviceMemory memory, uint64_t offset)
{
   VkSparseMemoryBind bind = {.resourceOffset = 0, .size = size, .memory = memory, .memoryOffset = offset};
   VkSparseBufferMemoryBindInfo buffer_bind = {buffer, 1, &bind};
   pthread_mutex_lock(&d->bind_lock);
   const uint64_t value = d->bound_value + 1;
   VkTimelineSemaphoreSubmitInfo timeline = {
      .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
      .signalSemaphoreValueCount = 1,
      .pSignalSemaphoreValues = &value,
   };
   VkBindSparseInfo info = {
      .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
      .pNext = &timeline,
      .bufferBindCount = 1,
      .pBufferBinds = &buffer_bind,
      .signalSemaphoreCount = 1,
      .pSignalSemaphores = &d->bound,
   };
   VkResult r = d->QueueBindSparse(d->bind_queue, 1, &info, VK_NULL_HANDLE);
   if (!r)
      d->bound_value = value;
   pthread_mutex_unlock(&d->bind_lock);
   return r;
}

static VkResult
bind_one(Device *d, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset)
{
   pthread_mutex_lock(&um.lock);
   uintptr_t size = (uintptr_t)map_get(&d->buffers, (uint64_t)buffer);
   Mirror *m = size ? map_get(&um.mirrors, (uint64_t)memory) : NULL;
   VkResult r = VK_SUCCESS;
   if (m) {
      window_add(d, buffer, m->start + offset, size - 1);
   } else if (size) {
      r = bind_whole(d, buffer, (size - 1 + PAGE - 1) & ~(PAGE - 1), memory, offset);
   }
   pthread_mutex_unlock(&um.lock);
   return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_BindBufferMemory(VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize offset)
{
   Device *d = device_of(device);
   if (converted(d, buffer))
      return bind_one(d, buffer, memory, offset);
   return d->BindBufferMemory(device, buffer, memory, offset);
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_BindBufferMemory2(VkDevice device, uint32_t count, const VkBindBufferMemoryInfo *infos)
{
   Device *d = device_of(device);
   bool any = false;
   for (uint32_t i = 0; i < count && !any; i++)
      any = converted(d, infos[i].buffer);
   if (!any)
      return d->BindBufferMemory2(device, count, infos);
   VkResult result = VK_SUCCESS;
   for (uint32_t i = 0; i < count; i++) {
      VkResult r = converted(d, infos[i].buffer) ? bind_one(d, infos[i].buffer, infos[i].memory, infos[i].memoryOffset)
                                                 : d->BindBufferMemory2(device, 1, &infos[i]);
      VkBindMemoryStatus *status = (VkBindMemoryStatus *)find(infos[i].pNext, VK_STRUCTURE_TYPE_BIND_MEMORY_STATUS);
      if (status && status->pResult)
         *status->pResult = r;
      if (r)
         result = r;
   }
   return result;
}

/* ------------------------------------------------------------------------ */
/* Submissions wait for the layer's binds                                   */

static Queue *
queue_of(Device *d, VkQueue queue)
{
   for (uint32_t q = 0; q < d->queue_count; q++)
      if (d->queues[q].queue == queue)
         return &d->queues[q];
   VkSemaphoreTypeCreateInfo type = {
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
      .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
   };
   VkSemaphoreCreateInfo sem = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &type};
   VkSemaphore done;
   if (d->CreateSemaphore(d->device, &sem, NULL, &done))
      return NULL;
   if (d->queue_count == d->queue_cap) {
      d->queue_cap = d->queue_cap ? d->queue_cap * 2 : 8;
      d->queues = realloc(d->queues, d->queue_cap * sizeof(*d->queues));
   }
   d->queues[d->queue_count] = (Queue){queue, done, 0};
   return &d->queues[d->queue_count++];
}

/* Whether this submission will wait for binds the card has not done yet. */
static void
count_wait(Device *d, uint64_t bound)
{
   um.counts[C_SUBMITS]++;
   uint64_t reached = 0;
   if (!bound || d->GetSemaphoreCounterValue(d->device, d->bound, &reached))
      return;
   const int64_t t = now_ns();
   /* Binds done since the last look: how long after their sending. */
   if (reached > d->bind_seen) {
      uint64_t from = d->bind_seen + 1;
      if (reached - from >= BIND_TIMES)
         from = reached - BIND_TIMES + 1;
      for (uint64_t v = from; v <= reached; v++) {
         const int64_t late = t - __atomic_load_n(&d->bind_sent[v % BIND_TIMES], __ATOMIC_RELAXED);
         if (late > (int64_t)um.counts[C_BIND_LATE_MAX_NS])
            um.counts[C_BIND_LATE_MAX_NS] = late;
         if (late >= 100000000)
            um.counts[C_BIND_LATE]++;
         /* The late ones by size and by what was sent before them: whether a
          * bind's time goes with its pages or with the queue in front of it. */
         if (late >= 500000000 && level() >= 1) {
            static int64_t said_at;
            static int said;
            if (t - said_at > 10000000000ll)
               said_at = t, said = 0;
            if (said++ < 8) {
               uint64_t before = 0;
               for (uint64_t w = v > 16 ? v - 16 : 1; w < v; w++)
                  before += __atomic_load_n(&d->bind_pages[w % BIND_TIMES], __ATOMIC_RELAXED);
               say(1, "a bind of %u ranges done %.0f ms after its sending; the 16 sendings before it %llu ranges, %llu sendings after it",
                   __atomic_load_n(&d->bind_pages[v % BIND_TIMES], __ATOMIC_RELAXED), late / 1e6,
                   (unsigned long long)before, (unsigned long long)(bound - v));
            }
         }
      }
      d->bind_seen = reached;
   }
   if (reached < bound) {
      um.counts[C_WAITED]++;
      if (bound - reached > um.counts[C_BIND_BEHIND_MAX])
         um.counts[C_BIND_BEHIND_MAX] = bound - reached;
   }
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_QueueSubmit2(VkQueue queue, uint32_t count, const VkSubmitInfo2 *submits, VkFence fence)
{
   Device *d = device_of(queue);
   if (!d->bind_queue)
      return d->QueueSubmit2(queue, count, submits, fence);
   pthread_mutex_lock(&um.lock);
   flush(d);
   Queue *q = queue_of(d, queue);
   const uint64_t bound = bound_now(d);
   const uint64_t done = q ? ++q->value : 0;
   count_wait(d, bound);
   pthread_mutex_unlock(&um.lock);
   if (!q)
      return d->QueueSubmit2(queue, count, submits, fence);

   VkSubmitInfo2 *copy = calloc(count ? count : 1, sizeof(*copy));
   memcpy(copy, submits, count * sizeof(*copy));
   uint32_t n = count;
   if (!n) {
      copy[0] = (VkSubmitInfo2){.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
      n = 1;
   }
   VkSemaphoreSubmitInfo *waits = NULL, *signals = NULL;
   if (bound) {
      waits = calloc(copy[0].waitSemaphoreInfoCount + 1, sizeof(*waits));
      memcpy(waits, copy[0].pWaitSemaphoreInfos, copy[0].waitSemaphoreInfoCount * sizeof(*waits));
      waits[copy[0].waitSemaphoreInfoCount] = (VkSemaphoreSubmitInfo){
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
         .semaphore = d->bound,
         .value = bound,
         .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
      };
      copy[0].pWaitSemaphoreInfos = waits;
      copy[0].waitSemaphoreInfoCount++;
   }
   VkSubmitInfo2 *last = &copy[n - 1];
   signals = calloc(last->signalSemaphoreInfoCount + 1, sizeof(*signals));
   memcpy(signals, last->pSignalSemaphoreInfos, last->signalSemaphoreInfoCount * sizeof(*signals));
   signals[last->signalSemaphoreInfoCount] = (VkSemaphoreSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
      .semaphore = q->done,
      .value = done,
      .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
   };
   last->pSignalSemaphoreInfos = signals;
   last->signalSemaphoreInfoCount++;
   VkResult r = d->QueueSubmit2(queue, n, copy, fence);
   free(waits);
   free(signals);
   free(copy);
   return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_QueueSubmit(VkQueue queue, uint32_t count, const VkSubmitInfo *submits, VkFence fence)
{
   Device *d = device_of(queue);
   if (!d->bind_queue)
      return d->QueueSubmit(queue, count, submits, fence);
   pthread_mutex_lock(&um.lock);
   flush(d);
   Queue *q = queue_of(d, queue);
   const uint64_t bound = bound_now(d);
   const uint64_t done = q ? ++q->value : 0;
   count_wait(d, bound);
   pthread_mutex_unlock(&um.lock);
   if (!q)
      return d->QueueSubmit(queue, count, submits, fence);
   /* One submission of its own before and after, around the caller's. */
   VkResult r;
   if (bound) {
      const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
      VkTimelineSemaphoreSubmitInfo timeline = {
         .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
         .waitSemaphoreValueCount = 1,
         .pWaitSemaphoreValues = &bound,
      };
      VkSubmitInfo wait = {
         .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
         .pNext = &timeline,
         .waitSemaphoreCount = 1,
         .pWaitSemaphores = &d->bound,
         .pWaitDstStageMask = &stage,
      };
      if ((r = d->QueueSubmit(queue, 1, &wait, VK_NULL_HANDLE)))
         return r;
   }
   if ((r = d->QueueSubmit(queue, count, submits, VK_NULL_HANDLE)))
      return r;
   VkTimelineSemaphoreSubmitInfo timeline = {
      .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
      .signalSemaphoreValueCount = 1,
      .pSignalSemaphoreValues = &done,
   };
   VkSubmitInfo signal = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .pNext = &timeline,
      .signalSemaphoreCount = 1,
      .pSignalSemaphores = &q->done,
   };
   return d->QueueSubmit(queue, 1, &signal, fence);
}

/* ------------------------------------------------------------------------ */
/* Pipelines, counted (VICTORY_UM_LOG=1): how many come with a pipeline cache
 * that has data, and how long the driver takes                             */

static Map cache_data; /* VkPipelineCache -> initial data size + 1 */
static pthread_mutex_t pipes_lock = PTHREAD_MUTEX_INITIALIZER;
static uint64_t pipes[2][8]; /* compute, graphics: made, with data, slow (>100 ms), slow with data, ns total, ns with data */
static int64_t pipes_said;

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreatePipelineCache(VkDevice device, const VkPipelineCacheCreateInfo *info, const VkAllocationCallbacks *alloc,
                          VkPipelineCache *out)
{
   Device *d = device_of(device);
   VkResult r = d->CreatePipelineCache(device, info, alloc, out);
   if (!r) {
      pthread_mutex_lock(&pipes_lock);
      map_put(&cache_data, (uint64_t)*out, (void *)(uintptr_t)(info->initialDataSize + 1));
      pthread_mutex_unlock(&pipes_lock);
   }
   return r;
}

static void
pipes_count(int kind, VkPipelineCache cache, int64_t ns)
{
   pthread_mutex_lock(&pipes_lock);
   uintptr_t data = cache ? (uintptr_t)map_get(&cache_data, (uint64_t)cache) : 0;
   const bool with = data > 1;
   const bool slow = ns > 100000000ll;
   uint64_t *p = pipes[kind];
   p[0]++;
   p[1] += with;
   p[2] += slow;
   p[3] += slow && with;
   p[4] += ns;
   if (with)
      p[5] += ns;
   const int64_t t = now_ns();
   if (t - pipes_said > 10000000000ll) {
      pipes_said = t;
      for (int k = 0; k < 2; k++) {
         p = pipes[k];
         say(1, "%s pipelines: %llu made, %llu with cache data; %llu took over 100 ms (%llu of them with data); "
             "mean %.1f ms, with data %.1f ms", k ? "graphics" : "compute",
             (unsigned long long)p[0], (unsigned long long)p[1], (unsigned long long)p[2],
             (unsigned long long)p[3], p[4] / 1e6 / (p[0] ? p[0] : 1), p[5] / 1e6 / (p[1] ? p[1] : 1));
      }
   }
   pthread_mutex_unlock(&pipes_lock);
}

/* VICTORY_UM_PIPEDUMP=<dir>: a line per pipeline stage (SPIR-V hash, descriptor mapping hash,
 * flags, ms), to tell two runs' requests for one pipeline apart. */
static FILE *pipedump;
static Map module_hash; /* VkShaderModule -> FNV of its SPIR-V */

static uint64_t
fnv(uint64_t h, const void *data, size_t n)
{
   const uint8_t *p = data;
   for (size_t i = 0; i < n; i++)
      h = (h ^ p[i]) * 0x100000001b3ull;
   return h;
}

static uint64_t
sampler_hash(uint64_t h, const VkSamplerCreateInfo *s)
{
   if (!s)
      return fnv(h, "-", 1);
   VkSamplerCreateInfo c = *s;
   c.pNext = NULL;
   return fnv(h, &c, sizeof(c));
}

static uint64_t
mapping_hash(const void *chain)
{
   const VkShaderDescriptorSetAndBindingMappingInfoEXT *m =
      find(chain, VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT);
   uint64_t h = 0xcbf29ce484222325ull;
   if (!m)
      return 0;
   for (uint32_t i = 0; i < m->mappingCount; i++) {
      VkDescriptorSetAndBindingMappingEXT c = m->pMappings[i];
      const VkSamplerCreateInfo *sampler = NULL;
      switch (c.source) {
      case VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT:
         sampler = c.sourceData.constantOffset.pEmbeddedSampler;
         c.sourceData.constantOffset.pEmbeddedSampler = NULL;
         break;
      case VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT:
         sampler = c.sourceData.pushIndex.pEmbeddedSampler;
         c.sourceData.pushIndex.pEmbeddedSampler = NULL;
         break;
      case VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_INDIRECT_INDEX_EXT:
         sampler = c.sourceData.indirectIndex.pEmbeddedSampler;
         c.sourceData.indirectIndex.pEmbeddedSampler = NULL;
         break;
      default:
         break;
      }
      c.pNext = NULL;
      h = fnv(h, &c, sizeof(c));
      h = sampler_hash(h, sampler);
   }
   return h;
}

static uint64_t
stage_hash(const VkPipelineShaderStageCreateInfo *st)
{
   const VkShaderModuleCreateInfo *inline_code = find(st->pNext, VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
   if (inline_code)
      return fnv(0xcbf29ce484222325ull, inline_code->pCode, inline_code->codeSize);
   pthread_mutex_lock(&pipes_lock);
   uint64_t h = (uintptr_t)map_get(&module_hash, (uint64_t)st->module);
   pthread_mutex_unlock(&pipes_lock);
   return h;
}


#define H0 0xcbf29ce484222325ull
#define HV(h, v) fnv((h), &(v), sizeof(v))

/* The sTypes of a chain, and of each structure the scalars (its pNext left out). */
static uint64_t
chain_hash(const void *chain, char *types, size_t room)
{
   uint64_t h = H0;
   size_t at = 0;
   if (room)
      types[0] = 0;
   for (const VkBaseInStructure *c = chain; c; c = c->pNext) {
      h = HV(h, c->sType);
      if (room > at + 12)
         at += snprintf(types + at, room - at, "%u,", (unsigned)c->sType);
      switch ((int)c->sType) {
      case VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO: {
         const VkPipelineCreateFlags2CreateInfo *f = (const void *)c;
         h = HV(h, f->flags);
         break;
      }
      case VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO: {
         const VkPipelineRenderingCreateInfo *x = (const void *)c;
         h = HV(h, x->viewMask);
         h = HV(h, x->colorAttachmentCount);
         h = fnv(h, x->pColorAttachmentFormats, x->colorAttachmentCount * sizeof(VkFormat));
         h = HV(h, x->depthAttachmentFormat);
         h = HV(h, x->stencilAttachmentFormat);
         break;
      }
      case VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO: {
         const VkPipelineRobustnessCreateInfo *x = (const void *)c;
         h = fnv(h, &x->storageBuffers, sizeof(*x) - offsetof(VkPipelineRobustnessCreateInfo, storageBuffers));
         break;
      }
      case VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT:
         h = HV(h, (uint64_t){mapping_hash(c)});
         break;
      default:
         break;
      }
   }
   return h;
}

static uint64_t
spec_hash(const VkSpecializationInfo *s)
{
   if (!s)
      return 0;
   uint64_t h = fnv(H0, s->pMapEntries, s->mapEntryCount * sizeof(*s->pMapEntries));
   return fnv(h, s->pData, s->dataSize);
}

/* A stage: code, entry, flags, specialization, chain. */
static void
stage_text(const VkPipelineShaderStageCreateInfo *st, char *out, size_t room)
{
   char types[256];
   const uint64_t chain = chain_hash(st->pNext, types, sizeof(types));
   /* The mappings' sources, a letter each (capital: with an embedded sampler). */
   char sources[96] = "";
   const VkShaderDescriptorSetAndBindingMappingInfoEXT *m =
      find(st->pNext, VK_STRUCTURE_TYPE_SHADER_DESCRIPTOR_SET_AND_BINDING_MAPPING_INFO_EXT);
   for (uint32_t i = 0; m && i < m->mappingCount && i < sizeof(sources) - 1; i++) {
      const VkDescriptorSetAndBindingMappingEXT *c = &m->pMappings[i];
      const void *sampler = c->source == VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT
                               ? (const void *)c->sourceData.constantOffset.pEmbeddedSampler
                            : c->source == VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_PUSH_INDEX_EXT
                               ? (const void *)c->sourceData.pushIndex.pEmbeddedSampler
                            : c->source == VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_INDIRECT_INDEX_EXT
                               ? (const void *)c->sourceData.indirectIndex.pEmbeddedSampler
                               : NULL;
      sources[i] = (sampler ? 'A' : 'a') + (char)(c->source < 25 ? c->source : 25);
      sources[i + 1] = 0;
   }
   snprintf(out, room, "s%x:%016llx/%s/f%x/sp%016llx/c%016llx[%s]/m%s", st->stage, (unsigned long long)stage_hash(st),
            st->pName ? st->pName : "-", st->flags, (unsigned long long)spec_hash(st->pSpecializationInfo),
            (unsigned long long)chain, types, sources);
}

static void
dump_compute(const VkComputePipelineCreateInfo *info, int64_t ns)
{
   if (!pipedump)
      return;
   char stage[512], types[256];
   stage_text(&info->stage, stage, sizeof(stage));
   const uint64_t chain = chain_hash(info->pNext, types, sizeof(types));
   pthread_mutex_lock(&pipes_lock);
   fprintf(pipedump, "C %s f%x L%d c%016llx[%s] %.1f\n", stage, info->flags, info->layout != VK_NULL_HANDLE,
           (unsigned long long)chain, types, ns / 1e6);
   fflush(pipedump);
   pthread_mutex_unlock(&pipes_lock);
}

static void
dump_graphics(const VkGraphicsPipelineCreateInfo *info, int64_t ns)
{
   if (!pipedump)
      return;
   char stages[2048] = "", types[256], t[256];
   size_t at = 0;
   for (uint32_t k = 0; k < info->stageCount && at < sizeof(stages) - 600; k++) {
      stage_text(&info->pStages[k], stages + at, sizeof(stages) - at);
      at += strlen(stages + at);
      stages[at++] = ' ';
      stages[at] = 0;
   }
   uint64_t vi = 0, ia = 0, ts = 0, vp = 0, rs = 0, ms = 0, ds = 0, cb = 0, dy = 0;
   if (info->pVertexInputState) {
      const VkPipelineVertexInputStateCreateInfo *x = info->pVertexInputState;
      vi = fnv(H0, x->pVertexBindingDescriptions, x->vertexBindingDescriptionCount * sizeof(*x->pVertexBindingDescriptions));
      vi = fnv(vi, x->pVertexAttributeDescriptions,
               x->vertexAttributeDescriptionCount * sizeof(*x->pVertexAttributeDescriptions));
      vi = HV(vi, (uint64_t){chain_hash(x->pNext, t, 0)});
   }
   if (info->pInputAssemblyState) {
      ia = HV(H0, info->pInputAssemblyState->topology);
      ia = HV(ia, info->pInputAssemblyState->primitiveRestartEnable);
   }
   if (info->pTessellationState)
      ts = HV(H0, info->pTessellationState->patchControlPoints);
   if (info->pViewportState) {
      vp = HV(H0, info->pViewportState->viewportCount);
      vp = HV(vp, info->pViewportState->scissorCount);
      vp = HV(vp, (uint64_t){chain_hash(info->pViewportState->pNext, t, 0)});
   }
   char rs_types[128] = "";
   if (info->pRasterizationState) {
      const VkPipelineRasterizationStateCreateInfo *x = info->pRasterizationState;
      rs = fnv(H0, &x->flags, sizeof(*x) - offsetof(VkPipelineRasterizationStateCreateInfo, flags));
      rs = HV(rs, (uint64_t){chain_hash(x->pNext, rs_types, sizeof(rs_types))});
   }
   if (info->pMultisampleState) {
      const VkPipelineMultisampleStateCreateInfo *x = info->pMultisampleState;
      ms = HV(H0, x->rasterizationSamples);
      ms = HV(ms, x->sampleShadingEnable);
      ms = HV(ms, x->minSampleShading);
      ms = HV(ms, x->alphaToCoverageEnable);
      ms = HV(ms, x->alphaToOneEnable);
      if (x->pSampleMask)
         ms = fnv(ms, x->pSampleMask, 4);
   }
   if (info->pDepthStencilState) {
      const VkPipelineDepthStencilStateCreateInfo *x = info->pDepthStencilState;
      ds = fnv(H0, &x->flags, sizeof(*x) - offsetof(VkPipelineDepthStencilStateCreateInfo, flags));
   }
   if (info->pColorBlendState) {
      const VkPipelineColorBlendStateCreateInfo *x = info->pColorBlendState;
      cb = HV(H0, x->logicOpEnable);
      cb = HV(cb, x->logicOp);
      cb = fnv(cb, x->pAttachments, x->attachmentCount * sizeof(*x->pAttachments));
      cb = fnv(cb, x->blendConstants, sizeof(x->blendConstants));
   }
   if (info->pDynamicState)
      dy = fnv(H0, info->pDynamicState->pDynamicStates,
               info->pDynamicState->dynamicStateCount * sizeof(VkDynamicState));
   const uint64_t chain = chain_hash(info->pNext, types, sizeof(types));
   pthread_mutex_lock(&pipes_lock);
   fprintf(pipedump,
           "G %s| f%x L%d R%d c%016llx[%s] vi%016llx ia%016llx ts%016llx vp%016llx rs%016llx[%s] ms%016llx "
           "ds%016llx cb%016llx dy%016llx %.1f\n",
           stages, info->flags, info->layout != VK_NULL_HANDLE, info->renderPass != VK_NULL_HANDLE,
           (unsigned long long)chain, types, (unsigned long long)vi, (unsigned long long)ia,
           (unsigned long long)ts, (unsigned long long)vp, (unsigned long long)rs, rs_types,
           (unsigned long long)ms, (unsigned long long)ds, (unsigned long long)cb, (unsigned long long)dy, ns / 1e6);
   fflush(pipedump);
   pthread_mutex_unlock(&pipes_lock);
}

/* VICTORY_UM_PIPECHECK=2: big programs' SPIR-V kept beside the cache data, as <dir>/<code>.spv. */
static void
keep_code(uint64_t h, const void *code, size_t size)
{
   const char *check = getenv("VICTORY_UM_PIPECHECK"), *dir = getenv("VICTORY_UM_PIPEDUMP");
   if (!check || atoi(check) < 2 || !dir || size < (256u << 10))
      return;
   char path[4200];
   snprintf(path, sizeof(path), "%s/%016llx.spv", dir, (unsigned long long)h);
   FILE *f = fopen(path, "wbx");
   if (f) {
      fwrite(code, 1, size, f);
      fclose(f);
   }
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateShaderModule(VkDevice device, const VkShaderModuleCreateInfo *info, const VkAllocationCallbacks *alloc,
                         VkShaderModule *out)
{
   Device *d = device_of(device);
   VkResult r = d->CreateShaderModule(device, info, alloc, out);
   if (!r && pipedump) {
      const uint64_t h = fnv(0xcbf29ce484222325ull, info->pCode, info->codeSize);
      pthread_mutex_lock(&pipes_lock);
      map_put(&module_hash, (uint64_t)*out, (void *)(uintptr_t)h);
      pthread_mutex_unlock(&pipes_lock);
      keep_code(h, info->pCode, info->codeSize);
   }
   return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateComputePipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                             const VkComputePipelineCreateInfo *infos, const VkAllocationCallbacks *alloc,
                             VkPipeline *out)
{
   Device *d = device_of(device);
   /* VICTORY_UM_PIPECHECK=2 (with VICTORY_UM_PIPEDUMP=<dir>): the cache data a
    * slow making left is kept in <dir>/<code>.bin, and a later process first
    * makes the pipeline from that alone: across processes, does it hold? */
   const char *pipecheck = getenv("VICTORY_UM_PIPECHECK");
   const char *dumpdir = getenv("VICTORY_UM_PIPEDUMP");
   char kept[4200] = "";
   if (pipecheck && atoi(pipecheck) >= 2 && dumpdir && count == 1) {
      const VkShaderModuleCreateInfo *inline_code = find(infos[0].stage.pNext, VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
      if (inline_code)
         keep_code(stage_hash(&infos[0].stage), inline_code->pCode, inline_code->codeSize);
      snprintf(kept, sizeof(kept), "%s/%016llx.bin", dumpdir, (unsigned long long)stage_hash(&infos[0].stage));
      FILE *f = fopen(kept, "rb");
      if (f) {
         fseek(f, 0, SEEK_END);
         const long size = ftell(f);
         rewind(f);
         void *data = malloc(size);
         if (data && fread(data, 1, size, f) == (size_t)size) {
            VkPipelineCacheCreateInfo ci = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, NULL, 0, size, data};
            VkPipelineCache c;
            if (!d->CreatePipelineCache(device, &ci, NULL, &c)) {
               VkPipeline p;
               const int64_t t1 = now_ns();
               VkResult r1 = d->CreateComputePipelines(device, c, 1, infos, NULL, &p);
               fprintf(stderr, "um-layer: pipecheck: %s: from the data a run before kept (%ld bytes): %.0f ms (r %d)\n",
                       kept, size, (now_ns() - t1) / 1e6, r1);
               if (!r1)
                  d->DestroyPipeline(device, p, NULL);
               d->DestroyPipelineCache(device, c, NULL);
            }
         }
         free(data);
         fclose(f);
         kept[0] = 0; /* tested: not kept again */
      }
   }
   const int64_t t0 = now_ns();
   VkResult r = d->CreateComputePipelines(device, cache, count, infos, alloc, out);
   const int64_t ns = now_ns() - t0;
   pipes_count(0, cache, ns);
   for (uint32_t i = 0; i < count; i++)
      dump_compute(&infos[i], ns);
   /* VICTORY_UM_PIPECHECK=1: a compute pipeline that took over a second is made
    * again from a cache of the data its own making left; fast means the driver
    * keeps such pipelines in its cache data. */
   const int check = pipecheck ? atoi(pipecheck) : 0;
   if (check && !r && cache && count == 1 && ns > 1000000000) {
      size_t size = 0;
      d->GetPipelineCacheData(device, cache, &size, NULL);
      void *data = malloc(size);
      if (data && check == 3 && kept[0]) {
         /* Only this pipeline's entry: made again into an empty cache. */
         VkPipelineCacheCreateInfo ci = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
         VkPipelineCache alone;
         VkPipeline p;
         if (!d->CreatePipelineCache(device, &ci, NULL, &alone)) {
            if (!d->CreateComputePipelines(device, alone, 1, infos, NULL, &p)) {
               d->DestroyPipeline(device, p, NULL);
               size_t n = 0;
               d->GetPipelineCacheData(device, alone, &n, NULL);
               void *one = malloc(n);
               if (one && !d->GetPipelineCacheData(device, alone, &n, one)) {
                  FILE *f = fopen(kept, "wb");
                  if (f) {
                     fwrite(one, 1, n, f);
                     fclose(f);
                  }
                  fprintf(stderr, "um-layer: pipecheck: kept %zu bytes alone (the cache it was made with: %zu)\n", n,
                          size);
               }
               free(one);
            }
            d->DestroyPipelineCache(device, alone, NULL);
         }
      } else if (data && !d->GetPipelineCacheData(device, cache, &size, data) && check == 2 && kept[0]) {
         FILE *f = fopen(kept, "wb");
         if (f) {
            fwrite(data, 1, size, f);
            fclose(f);
         }
      } else if (data && check == 1) {
         VkPipelineCacheCreateInfo ci = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, NULL, 0, size, data};
         VkPipelineCache again;
         if (!d->CreatePipelineCache(device, &ci, NULL, &again)) {
            VkPipeline p;
            const int64_t t1 = now_ns();
            VkResult r2 = d->CreateComputePipelines(device, again, 1, infos, NULL, &p);
            const int64_t ns2 = now_ns() - t1;
            size_t after = 0;
            d->GetPipelineCacheData(device, again, &after, NULL);
            /* And once more without any cache, for the compile time alone. */
            fprintf(stderr, "um-layer: pipecheck: made in %.0f ms; again from its cache data (%zu bytes) in %.0f ms (r %d, data after %zu)\n",
                    ns / 1e6, size, ns2 / 1e6, r2, after);
            if (!r2)
               d->DestroyPipeline(device, p, NULL);
            d->DestroyPipelineCache(device, again, NULL);
         }
      }
      free(data);
   }
   return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL
layer_CreateGraphicsPipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                              const VkGraphicsPipelineCreateInfo *infos, const VkAllocationCallbacks *alloc,
                              VkPipeline *out)
{
   Device *d = device_of(device);
   const int64_t t0 = now_ns();
   VkResult r = d->CreateGraphicsPipelines(device, cache, count, infos, alloc, out);
   const int64_t ns = now_ns() - t0;
   pipes_count(1, cache, ns);
   for (uint32_t i = 0; i < count; i++)
      dump_graphics(&infos[i], ns);
   return r;
}

/* ------------------------------------------------------------------------ */
/* Dispatch                                                                 */

static PFN_vkVoidFunction device_function(const char *name);

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
layer_GetDeviceProcAddr(VkDevice device, const char *name)
{
   PFN_vkVoidFunction f = device_function(name);
   if (f)
      return f;
   Device *d = device_of(device);
   return d ? d->gdpa(device, name) : NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL layer_GetInstanceProcAddr(VkInstance instance, const char *name);

static PFN_vkVoidFunction
device_function(const char *name)
{
#define D(api, fn)                                                                                                    \
   if (!strcmp(name, api))                                                                                            \
      return (PFN_vkVoidFunction)fn;
   D("vkGetDeviceProcAddr", layer_GetDeviceProcAddr)
   D("vkDestroyDevice", layer_DestroyDevice)
   D("vkAllocateMemory", layer_AllocateMemory)
   D("vkFreeMemory", layer_FreeMemory)
   D("vkMapMemory", layer_MapMemory)
   D("vkUnmapMemory", layer_UnmapMemory)
   D("vkMapMemory2", layer_MapMemory2)
   D("vkMapMemory2KHR", layer_MapMemory2)
   D("vkUnmapMemory2", layer_UnmapMemory2)
   D("vkUnmapMemory2KHR", layer_UnmapMemory2)
   D("vkGetDeviceMemoryCommitment", layer_GetDeviceMemoryCommitment)
   D("vkGetMemoryHostPointerPropertiesEXT", layer_GetMemoryHostPointerPropertiesEXT)
   D("vkCreateBuffer", layer_CreateBuffer)
   D("vkDestroyBuffer", layer_DestroyBuffer)
   D("vkGetBufferMemoryRequirements", layer_GetBufferMemoryRequirements)
   D("vkGetBufferMemoryRequirements2", layer_GetBufferMemoryRequirements2)
   D("vkGetBufferMemoryRequirements2KHR", layer_GetBufferMemoryRequirements2)
   D("vkBindBufferMemory", layer_BindBufferMemory)
   D("vkBindBufferMemory2", layer_BindBufferMemory2)
   D("vkBindBufferMemory2KHR", layer_BindBufferMemory2)
   D("vkQueueSubmit", layer_QueueSubmit)
   D("vkQueueSubmit2", layer_QueueSubmit2)
   D("vkQueueSubmit2KHR", layer_QueueSubmit2)
   D("vkCreatePipelineCache", layer_CreatePipelineCache)
   D("vkCreateShaderModule", layer_CreateShaderModule)
   D("vkCreateComputePipelines", layer_CreateComputePipelines)
   D("vkCreateGraphicsPipelines", layer_CreateGraphicsPipelines)
#undef D
   return NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
layer_GetInstanceProcAddr(VkInstance instance, const char *name)
{
   if (!strcmp(name, "vkGetInstanceProcAddr"))
      return (PFN_vkVoidFunction)layer_GetInstanceProcAddr;
   if (!strcmp(name, "vkCreateInstance"))
      return (PFN_vkVoidFunction)layer_CreateInstance;
   if (!strcmp(name, "vkDestroyInstance"))
      return (PFN_vkVoidFunction)layer_DestroyInstance;
   if (!strcmp(name, "vkCreateDevice"))
      return (PFN_vkVoidFunction)layer_CreateDevice;
   PFN_vkVoidFunction f = device_function(name);
   if (f)
      return f;
   Instance *i = instance ? instance_of(instance) : NULL;
   return i ? i->gipa(instance, name) : NULL;
}

EXPORT VKAPI_ATTR VkResult VKAPI_CALL
vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *v)
{
   if (v->loaderLayerInterfaceVersion > 2)
      v->loaderLayerInterfaceVersion = 2;
   v->pfnGetInstanceProcAddr = layer_GetInstanceProcAddr;
   v->pfnGetDeviceProcAddr = layer_GetDeviceProcAddr;
   v->pfnGetPhysicalDeviceProcAddr = NULL;
   return VK_SUCCESS;
}

EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
victory_um_GetInstanceProcAddr(VkInstance instance, const char *name)
{
   return layer_GetInstanceProcAddr(instance, name);
}

EXPORT VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
victory_um_GetDeviceProcAddr(VkDevice device, const char *name)
{
   return layer_GetDeviceProcAddr(device, name);
}
