/*
 * Copyright 2020 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "vkr_context.h"

#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>

#include "util/anon_file.h"
#include "venus-protocol/vn_protocol_renderer_dispatches.h"

#define XXH_INLINE_ALL
#include "util/xxhash.h"

#include "vkr_acceleration_structure.h"
#include "vkr_buffer.h"
#include "vkr_command_buffer.h"
#include "vkr_context.h"
#include "vkr_cs.h"
#include "vkr_descriptor_heap.h"
#include "vkr_descriptor_set.h"
#include "vkr_device.h"
#include "vkr_device_memory.h"
#include "vkr_host_copy.h"
#include "vkr_image.h"
#include "vkr_instance.h"
#include "vkr_physical_device.h"
#include "vkr_pipeline.h"
#include "vkr_query_pool.h"
#include "vkr_queue.h"
#include "vkr_render_pass.h"
#include "vkr_ring.h"
#include "vkr_transport.h"

static struct hash_table *vkr_resource_table;
static mtx_t vkr_resource_mutex;
static uint32_t vkr_resource_table_ref;

static mtx_t vkr_resource_table_ref_mutex;
static once_flag vkr_resource_table_ref_mutex_once = ONCE_FLAG_INIT;

static inline void
vkr_context_free_resource(struct hash_entry *entry);
static inline void
vkr_context_free_resource_ref(struct hash_entry *entry);
static inline const char *
vkr_context_get_name(const struct vkr_context *ctx);
static bool
vkr_context_init_resource_table(struct vkr_context *ctx);
static void
vkr_context_fini_resource_table(struct vkr_context *ctx);

static void
vkr_context_init_resource_table_ref_mutex(void)
{
   int ret = mtx_init(&vkr_resource_table_ref_mutex, mtx_plain);
   assert(ret == thrd_success);
}

static bool
vkr_context_ref_resource_table(void)
{
   call_once(&vkr_resource_table_ref_mutex_once,
             vkr_context_init_resource_table_ref_mutex);

   mtx_lock(&vkr_resource_table_ref_mutex);

   if (!vkr_resource_table_ref) {
      if (mtx_init(&vkr_resource_mutex, mtx_plain) != thrd_success) {
         mtx_unlock(&vkr_resource_table_ref_mutex);
         return false;
      }

      vkr_resource_table =
         _mesa_hash_table_create(NULL, _mesa_hash_u32, _mesa_key_u32_equal);
      if (!vkr_resource_table) {
         mtx_destroy(&vkr_resource_mutex);
         mtx_unlock(&vkr_resource_table_ref_mutex);
         return false;
      }
   }

   vkr_resource_table_ref++;
   mtx_unlock(&vkr_resource_table_ref_mutex);
   return true;
}

static void
vkr_context_unref_resource_table(void)
{
   call_once(&vkr_resource_table_ref_mutex_once,
             vkr_context_init_resource_table_ref_mutex);

   mtx_lock(&vkr_resource_table_ref_mutex);
   assert(vkr_resource_table_ref);
   if (--vkr_resource_table_ref == 0) {
      _mesa_hash_table_destroy(vkr_resource_table, vkr_context_free_resource);
      vkr_resource_table = NULL;
      mtx_destroy(&vkr_resource_mutex);
   }
   mtx_unlock(&vkr_resource_table_ref_mutex);
}

void
vkr_context_add_instance(struct vkr_context *ctx,
                         struct vkr_instance *instance,
                         const char *name)
{
   vkr_context_add_object(ctx, &instance->base);

   assert(!ctx->instance);
   ctx->instance = instance;

   if (name && name[0] != '\0') {
      assert(!ctx->instance_name);
      ctx->instance_name = strdup(name);
   }
}

void
vkr_context_remove_instance(struct vkr_context *ctx, struct vkr_instance *instance)
{
   assert(ctx->instance && ctx->instance == instance);
   ctx->instance = NULL;

   if (ctx->instance_name) {
      free(ctx->instance_name);
      ctx->instance_name = NULL;
   }

   vkr_context_remove_object(ctx, &instance->base);
}

static void
vkr_dispatch_debug_log(UNUSED struct vn_dispatch_context *dispatch, const char *msg)
{
   vkr_log(msg);
}

static void
vkr_context_init_dispatch(struct vkr_context *ctx)
{
   struct vn_dispatch_context *dispatch = &ctx->dispatch;

   dispatch->data = ctx;
   dispatch->debug_log = vkr_dispatch_debug_log;

   dispatch->encoder = (struct vn_cs_encoder *)&ctx->encoder;
   dispatch->decoder = (struct vn_cs_decoder *)&ctx->decoder;

   vkr_context_init_transport_dispatch(ctx);

   vkr_context_init_instance_dispatch(ctx);
   vkr_context_init_physical_device_dispatch(ctx);
   vkr_context_init_device_dispatch(ctx);

   vkr_context_init_queue_dispatch(ctx);
   vkr_context_init_fence_dispatch(ctx);
   vkr_context_init_semaphore_dispatch(ctx);
   vkr_context_init_event_dispatch(ctx);

   vkr_context_init_device_memory_dispatch(ctx);

   vkr_context_init_buffer_dispatch(ctx);
   vkr_context_init_buffer_view_dispatch(ctx);

   vkr_context_init_image_dispatch(ctx);
   vkr_context_init_image_view_dispatch(ctx);
   vkr_context_init_sampler_dispatch(ctx);
   vkr_context_init_sampler_ycbcr_conversion_dispatch(ctx);

   vkr_context_init_descriptor_heap_dispatch(ctx);
   vkr_context_init_descriptor_set_layout_dispatch(ctx);
   vkr_context_init_descriptor_pool_dispatch(ctx);
   vkr_context_init_descriptor_set_dispatch(ctx);
   vkr_context_init_descriptor_update_template_dispatch(ctx);

   vkr_context_init_render_pass_dispatch(ctx);
   vkr_context_init_framebuffer_dispatch(ctx);

   vkr_context_init_query_pool_dispatch(ctx);

   vkr_context_init_shader_module_dispatch(ctx);
   vkr_context_init_pipeline_layout_dispatch(ctx);
   vkr_context_init_pipeline_cache_dispatch(ctx);
   vkr_context_init_pipeline_dispatch(ctx);

   vkr_context_init_command_pool_dispatch(ctx);
   vkr_context_init_command_buffer_dispatch(ctx);

   vkr_context_init_host_copy_dispatch(ctx);

   vkr_context_init_acceleration_structure_dispatch(ctx);
}

static inline void
vkr_context_init_proc_table(struct vkr_context *ctx)
{
   /* Get vkGetInstanceProcAddr from libvulkan */
   ctx->get_proc_addr = ctx->vulkan_library.GetInstanceProcAddr;
   vn_util_init_global_proc_table(ctx->get_proc_addr, &ctx->proc_table);
}

bool
vkr_context_submit_fence(struct vkr_context *ctx,
                         uint32_t flags,
                         uint32_t ring_idx,
                         uint64_t fence_id)
{
   /* retire fence on cpu timeline directly */
   if (ring_idx == 0) {
      ctx->retire_fence(ctx->ctx_id, ring_idx, fence_id);
      return true;
   }

   if (ring_idx >= ARRAY_SIZE(ctx->sync_queues) || !ctx->sync_queues[ring_idx]) {
      vkr_log("submit_fence: invalid ring_idx %u", ring_idx);
      return false;
   }

   /* always merge fences */
   assert(!(flags & ~VIRGL_RENDERER_FENCE_FLAG_MERGEABLE));
   flags = VIRGL_RENDERER_FENCE_FLAG_MERGEABLE;
   bool ok = vkr_queue_sync_submit(ctx->sync_queues[ring_idx], flags, ring_idx, fence_id);

   return ok;
}

bool
vkr_context_submit_cmd(struct vkr_context *ctx, const void *buffer, size_t size)
{
   /* CS error is considered fatal (destroy the context?) */
   if (vkr_context_get_fatal(ctx)) {
      vkr_log("submit_cmd: early bail due to fatal decoder state");
      return false;
   }

   vkr_cs_decoder_set_buffer_stream(&ctx->decoder, buffer, size);

   while (vkr_cs_decoder_has_command(&ctx->decoder)) {
      vn_dispatch_command(&ctx->dispatch);
      if (vkr_context_get_fatal(ctx)) {
         vkr_log("submit_cmd: vn_dispatch_command failed");

         vkr_cs_decoder_reset(&ctx->decoder);
         return false;
      }
   }

   vkr_cs_decoder_reset(&ctx->decoder);
   return true;
}

static inline void
vkr_context_free_resource(struct hash_entry *entry)
{
   struct vkr_resource *res = entry->data;
   if (res->fd_type == VIRGL_RESOURCE_FD_SHM)
      munmap(res->u.data, res->size);
   else if (res->u.fd >= 0)
      close(res->u.fd);
   free(res);
}

struct vkr_context_resource_ref {
   uint32_t res_id;
   uint32_t count;
};

static inline void
vkr_context_free_resource_ref(struct hash_entry *entry)
{
   free(entry->data);
}

static inline bool
vkr_context_uses_shared_resource_table(const struct vkr_context *ctx)
{
   return ctx->global_resource_ids;
}

static bool
vkr_context_init_resource_table(struct vkr_context *ctx)
{
   if (mtx_init(&ctx->resource_mutex, mtx_plain) != thrd_success)
      return false;

   ctx->resource_table =
      _mesa_hash_table_create(NULL, _mesa_hash_u32, _mesa_key_u32_equal);
   if (!ctx->resource_table) {
      mtx_destroy(&ctx->resource_mutex);
      return false;
   }

   if (vkr_context_uses_shared_resource_table(ctx) &&
       !vkr_context_ref_resource_table()) {
      _mesa_hash_table_destroy(ctx->resource_table, vkr_context_free_resource_ref);
      mtx_destroy(&ctx->resource_mutex);
      return false;
   }

   return true;
}

static void
vkr_context_remove_global_resource_locked(uint32_t res_id)
{
   struct hash_entry *entry = _mesa_hash_table_search(vkr_resource_table, &res_id);
   if (likely(entry)) {
      struct vkr_resource *res = entry->data;
      if (res->refcount > 1)
         res->refcount--;
      else {
         _mesa_hash_table_remove(vkr_resource_table, entry);
         struct hash_entry removed_entry = { .data = res };
         vkr_context_free_resource(&removed_entry);
      }
   }
}

static bool
vkr_context_add_resource_ref_locked(struct vkr_context *ctx, uint32_t res_id)
{
   struct hash_entry *entry = _mesa_hash_table_search(ctx->resource_table, &res_id);
   if (entry) {
      struct vkr_context_resource_ref *ref = entry->data;
      ref->count++;
      return true;
   }

   struct vkr_context_resource_ref *ref = malloc(sizeof(*ref));
   if (!ref)
      return false;

   ref->res_id = res_id;
   ref->count = 1;

   entry = _mesa_hash_table_insert(ctx->resource_table, &ref->res_id, ref);
   if (!entry) {
      free(ref);
      return false;
   }

   return true;
}

static bool
vkr_context_remove_resource_ref_locked(struct vkr_context *ctx, uint32_t res_id)
{
   struct hash_entry *entry = _mesa_hash_table_search(ctx->resource_table, &res_id);
   if (!entry)
      return false;

   struct vkr_context_resource_ref *ref = entry->data;
   assert(ref->count);
   if (--ref->count)
      return true;

   _mesa_hash_table_remove(ctx->resource_table, entry);
   struct hash_entry removed_entry = { .data = ref };
   vkr_context_free_resource_ref(&removed_entry);
   return true;
}

static bool
vkr_context_has_resource_ref_locked(struct vkr_context *ctx, uint32_t res_id)
{
   return _mesa_hash_table_search(ctx->resource_table, &res_id);
}

static void
vkr_context_release_resource_ref(UNUSED const void *key, void *data, UNUSED void *closure)
{
   struct vkr_context_resource_ref *ref = data;

   for (uint32_t i = 0; i < ref->count; i++)
      vkr_context_remove_global_resource_locked(ref->res_id);
}

struct vkr_context_resource_log_state {
   struct vkr_context *ctx;
   uint32_t count;
};

static void
vkr_context_log_shared_resource_ref(UNUSED const void *key, void *data, void *closure)
{
   struct vkr_context_resource_log_state *state = closure;
   const struct vkr_context_resource_ref *ref = data;
   const struct hash_entry *entry =
      _mesa_hash_table_search(vkr_resource_table, &ref->res_id);

   state->count++;
   if (!entry) {
      vkr_log("context %d (%s) destroyed with missing resource ref: "
              "res_id=%u local_refcount=%u",
              state->ctx->ctx_id, vkr_context_get_name(state->ctx), ref->res_id,
              ref->count);
      return;
   }

   const struct vkr_resource *res = entry->data;
   vkr_log("context %d (%s) destroyed with resource ref: res_id=%u "
           "blob_id=%" PRIu64 " global_refcount=%u local_refcount=%u "
           "owner_ctx_id=%u fd_type=%d size=%zu",
           state->ctx->ctx_id, vkr_context_get_name(state->ctx), res->res_id,
           res->blob_id, res->refcount, ref->count, res->owner_ctx_id, res->fd_type,
           res->size);
}

static void
vkr_context_fini_resource_table(struct vkr_context *ctx)
{
   if (vkr_context_uses_shared_resource_table(ctx)) {
      mtx_lock(&vkr_resource_mutex);
      mtx_lock(&ctx->resource_mutex);
      hash_table_call_foreach(ctx->resource_table, vkr_context_release_resource_ref,
                              NULL);
      mtx_unlock(&ctx->resource_mutex);
      mtx_unlock(&vkr_resource_mutex);

      _mesa_hash_table_destroy(ctx->resource_table, vkr_context_free_resource_ref);
      mtx_destroy(&ctx->resource_mutex);
      vkr_context_unref_resource_table();
      return;
   }

   _mesa_hash_table_destroy(ctx->resource_table, vkr_context_free_resource);
   mtx_destroy(&ctx->resource_mutex);
}

static inline bool
vkr_context_add_resource(struct vkr_context *ctx, struct vkr_resource *res)
{
   if (vkr_context_uses_shared_resource_table(ctx)) {
      bool ret = false;

      mtx_lock(&vkr_resource_mutex);
      mtx_lock(&ctx->resource_mutex);

      if (_mesa_hash_table_search(vkr_resource_table, &res->res_id))
         goto out_shared;

      if (!vkr_context_add_resource_ref_locked(ctx, res->res_id))
         goto out_shared;

      if (!_mesa_hash_table_insert(vkr_resource_table, &res->res_id, res)) {
         vkr_context_remove_resource_ref_locked(ctx, res->res_id);
         goto out_shared;
      }

      ret = true;

   out_shared:
      mtx_unlock(&ctx->resource_mutex);
      mtx_unlock(&vkr_resource_mutex);
      return ret;
   }

   mtx_lock(&ctx->resource_mutex);
   if (_mesa_hash_table_search(ctx->resource_table, &res->res_id)) {
      mtx_unlock(&ctx->resource_mutex);
      return false;
   }
   struct hash_entry *entry =
      _mesa_hash_table_insert(ctx->resource_table, &res->res_id, res);
   mtx_unlock(&ctx->resource_mutex);
   return entry;
}

static inline void
vkr_context_remove_resource(struct vkr_context *ctx, uint32_t res_id)
{
   if (vkr_context_uses_shared_resource_table(ctx)) {
      mtx_lock(&vkr_resource_mutex);
      mtx_lock(&ctx->resource_mutex);

      if (vkr_context_remove_resource_ref_locked(ctx, res_id))
         vkr_context_remove_global_resource_locked(res_id);

      mtx_unlock(&ctx->resource_mutex);
      mtx_unlock(&vkr_resource_mutex);
      return;
   }

   mtx_lock(&ctx->resource_mutex);
   struct hash_entry *entry = _mesa_hash_table_search(ctx->resource_table, &res_id);
   if (likely(entry)) {
      struct vkr_resource *res = entry->data;
      if (res->refcount > 1)
         res->refcount--;
      else {
         _mesa_hash_table_remove(ctx->resource_table, entry);
         struct hash_entry removed_entry = { .data = res };
         vkr_context_free_resource(&removed_entry);
      }
   }
   mtx_unlock(&ctx->resource_mutex);
}

static void
vkr_context_log_resource_ref(UNUSED const void *key, void *data, void *closure)
{
   struct vkr_context_resource_log_state *state = closure;
   const struct vkr_resource *res = data;

   if (res->owner_ctx_id != state->ctx->ctx_id)
      return;

   state->count++;
   vkr_log("context %d (%s) destroyed with resource ref: res_id=%u "
           "blob_id=%" PRIu64 " refcount=%u fd_type=%d size=%zu",
           state->ctx->ctx_id, vkr_context_get_name(state->ctx), res->res_id,
           res->blob_id, res->refcount, res->fd_type, res->size);
}

static void
vkr_context_log_resource_refs(struct vkr_context *ctx)
{
   struct vkr_context_resource_log_state state = {
      .ctx = ctx,
   };

   if (vkr_context_uses_shared_resource_table(ctx)) {
      mtx_lock(&vkr_resource_mutex);
      mtx_lock(&ctx->resource_mutex);
      hash_table_call_foreach(ctx->resource_table, vkr_context_log_shared_resource_ref,
                              &state);
      mtx_unlock(&ctx->resource_mutex);
      mtx_unlock(&vkr_resource_mutex);
   } else {
      mtx_lock(&ctx->resource_mutex);
      hash_table_call_foreach(ctx->resource_table, vkr_context_log_resource_ref,
                              &state);
      mtx_unlock(&ctx->resource_mutex);
   }

   if (state.count) {
      vkr_log("destroyed context %d (%s) with %u resource%s still referenced",
              ctx->ctx_id, vkr_context_get_name(ctx), state.count,
              state.count == 1 ? "" : "s");
   }
}

struct vkr_resource *
vkr_context_get_resource(struct vkr_context *ctx, uint32_t res_id)
{
   struct vkr_resource *res;

   if (vkr_context_uses_shared_resource_table(ctx)) {
      mtx_lock(&vkr_resource_mutex);
      mtx_lock(&ctx->resource_mutex);

      if (vkr_context_has_resource_ref_locked(ctx, res_id)) {
         const struct hash_entry *entry =
            _mesa_hash_table_search(vkr_resource_table, &res_id);
         res = likely(entry) ? entry->data : NULL;
      } else {
         res = NULL;
      }

      mtx_unlock(&ctx->resource_mutex);
      mtx_unlock(&vkr_resource_mutex);
      return res;
   }

   mtx_lock(&ctx->resource_mutex);
   const struct hash_entry *entry = _mesa_hash_table_search(ctx->resource_table, &res_id);
   res = likely(entry) ? entry->data : NULL;
   mtx_unlock(&ctx->resource_mutex);

   return res;
}

static bool
vkr_context_import_resource_internal(struct vkr_context *ctx,
                                     uint32_t res_id,
                                     uint64_t blob_id,
                                     uint64_t blob_size,
                                     enum virgl_resource_fd_type fd_type,
                                     int fd,
                                     void *mmap_ptr,
                                     bool allow_existing)
{
   if (vkr_context_uses_shared_resource_table(ctx)) {
      mtx_lock(&vkr_resource_mutex);
      mtx_lock(&ctx->resource_mutex);

      struct hash_entry *existing_entry =
         _mesa_hash_table_search(vkr_resource_table, &res_id);
      if (existing_entry) {
         if (!allow_existing) {
            mtx_unlock(&ctx->resource_mutex);
            mtx_unlock(&vkr_resource_mutex);
            return false;
         }

         if (!vkr_context_add_resource_ref_locked(ctx, res_id)) {
            mtx_unlock(&ctx->resource_mutex);
            mtx_unlock(&vkr_resource_mutex);
            return false;
         }

         /* Keep the existing object and drop the duplicate handle/mapping supplied
          * by this import.  This is expected when a globally visible resource is
          * imported into another context.
          */
         struct vkr_resource *existing = existing_entry->data;
         existing->refcount++;
         mtx_unlock(&ctx->resource_mutex);
         mtx_unlock(&vkr_resource_mutex);
         if (mmap_ptr)
            munmap(mmap_ptr, blob_size);
         else if (fd >= 0)
            close(fd);
         return true;
      }

      mtx_unlock(&ctx->resource_mutex);
      mtx_unlock(&vkr_resource_mutex);
   } else {
      mtx_lock(&ctx->resource_mutex);
      struct hash_entry *existing_entry =
         _mesa_hash_table_search(ctx->resource_table, &res_id);
      if (existing_entry) {
         if (!allow_existing) {
            mtx_unlock(&ctx->resource_mutex);
            return false;
         }

         /* Keep the existing object and drop the duplicate handle/mapping supplied
          * by this import.  This is expected when a resource is imported after it
          * is already visible to the context.
          */
         struct vkr_resource *existing = existing_entry->data;
         existing->refcount++;
         mtx_unlock(&ctx->resource_mutex);
         if (mmap_ptr)
            munmap(mmap_ptr, blob_size);
         else if (fd >= 0)
            close(fd);
         return true;
      }
      mtx_unlock(&ctx->resource_mutex);
   }

   struct vkr_resource *res = malloc(sizeof(*res));
   if (!res)
      return false;

   res->res_id = res_id;
   res->refcount = 1;
   res->owner_ctx_id = ctx->ctx_id;
   res->blob_id = blob_id;
   res->fd_type = fd_type;
   res->size = blob_size;

   /* fd and mmap_ptr cannot be valid at the same time, but allowed to be -1 and NULL */
   assert(fd < 0 || !mmap_ptr);
   if (mmap_ptr)
      res->u.data = mmap_ptr;
   else
      res->u.fd = fd;

   if (!vkr_context_add_resource(ctx, res)) {
      free(res);
      return false;
   }

   return true;
}

static bool
vkr_context_import_resource_from_shm(struct vkr_context *ctx,
                                     uint32_t res_id,
                                     uint64_t blob_size,
                                     int fd)
{
   void *mmap_ptr = mmap(NULL, blob_size, PROT_WRITE | PROT_READ, MAP_SHARED, fd, 0);
   if (mmap_ptr == MAP_FAILED)
      return false;

   if (!vkr_context_import_resource_internal(ctx, res_id, 0, blob_size,
                                             VIRGL_RESOURCE_FD_SHM, -1, mmap_ptr,
                                             true)) {
      munmap(mmap_ptr, blob_size);
      return false;
   }

   return true;
}

static bool
vkr_context_create_resource_from_shm(struct vkr_context *ctx,
                                     uint32_t res_id,
                                     uint64_t blob_size,
                                     struct virgl_context_blob *out_blob)
{
   if (vkr_context_get_resource(ctx, res_id))
      return false;

   /* Round up to host page size. The VMM maps this resource with
    * MAP_FIXED which requires page-aligned sizes.
    */
   const size_t page_size = getpagesize();
   const uint64_t alloc_size = (blob_size + page_size - 1) & ~(page_size - 1);

   int fd = os_create_anonymous_file(alloc_size, "vkr-shmem");
   if (fd < 0)
      return false;

   void *mmap_ptr = mmap(NULL, alloc_size, PROT_WRITE | PROT_READ, MAP_SHARED, fd, 0);
   if (mmap_ptr == MAP_FAILED) {
      close(fd);
      return false;
   }

   if (!vkr_context_import_resource_internal(ctx, res_id, 0, alloc_size,
                                             VIRGL_RESOURCE_FD_SHM, -1, mmap_ptr,
                                             false)) {
      munmap(mmap_ptr, alloc_size);
      close(fd);
      return false;
   }

   *out_blob = (struct virgl_context_blob){
      .type = VIRGL_RESOURCE_FD_SHM,
      .u.fd = fd,
      .map_info = VIRGL_RENDERER_MAP_CACHE_CACHED,
   };

   return true;
}

static bool
vkr_context_create_resource_from_device_memory(struct vkr_context *ctx,
                                               uint32_t res_id,
                                               uint64_t blob_id,
                                               uint64_t blob_size,
                                               uint32_t blob_flags,
                                               struct virgl_context_blob *out_blob)
{
   if (vkr_context_get_resource(ctx, res_id))
      return false;

   struct vkr_device_memory *mem = vkr_context_get_object(ctx, blob_id);
   if (!mem || mem->base.type != VK_OBJECT_TYPE_DEVICE_MEMORY)
      return false;

   struct virgl_context_blob blob;
   if (!vkr_device_memory_export_blob(mem, blob_size, blob_flags, &blob))
      return false;

   /* If memory might get exported, store a dup'ed fd in vkr_resource for:
    * - vkAllocateMemory for dma_buf import
    * - vkGetMemoryFdPropertiesKHR for dma_buf fd properties query
    */
   int res_fd = -1;
   if (mem->might_export) {
      res_fd = os_dupfd_cloexec(blob.u.fd);
      if (res_fd < 0) {
         close(blob.u.fd);
         return false;
      }
   }

   if (!vkr_context_import_resource_internal(ctx, res_id, blob_id, blob_size,
                                             blob.type, res_fd, NULL, false)) {
      if (res_fd >= 0)
         close(res_fd);
      close(blob.u.fd);
      return false;
   }

   *out_blob = blob;

   return true;
}

bool
vkr_context_create_resource(struct vkr_context *ctx,
                            uint32_t res_id,
                            uint64_t blob_id,
                            uint64_t blob_size,
                            uint32_t blob_flags,
                            struct virgl_context_blob *out_blob)
{
   /* blob_id == 0 does not refer to an existing VkDeviceMemory, but implies a shm
    * allocation. It is logically contiguous and it can be exported.
    */
   if (!blob_id && blob_flags == VIRGL_RENDERER_BLOB_FLAG_USE_MAPPABLE)
      return vkr_context_create_resource_from_shm(ctx, res_id, blob_size, out_blob);

   return vkr_context_create_resource_from_device_memory(ctx, res_id, blob_id, blob_size,
                                                         blob_flags, out_blob);
}

bool
vkr_context_import_resource(struct vkr_context *ctx,
                            uint32_t res_id,
                            enum virgl_resource_fd_type fd_type,
                            int fd,
                            uint64_t size)
{
   if (fd_type == VIRGL_RESOURCE_FD_SHM)
      return vkr_context_import_resource_from_shm(ctx, res_id, size, fd);

   return vkr_context_import_resource_internal(ctx, res_id, 0, size, fd_type, fd, NULL,
                                               true);
}

void
vkr_context_destroy_resource(struct vkr_context *ctx, uint32_t res_id)
{
   struct vkr_resource *res = vkr_context_get_resource(ctx, res_id);
   if (!res)
      return;

   if (!vkr_cs_encoder_check_stream(&ctx->encoder, res))
      vkr_context_set_fatal(ctx);

   mtx_lock(&ctx->ring_mutex);
   list_for_each_entry_safe (struct vkr_ring, ring, &ctx->rings, head) {
      if (ring->resource == res ||
          !vkr_cs_decoder_check_stream(&ring->decoder, res) ||
          !vkr_cs_encoder_check_stream(&ring->encoder, res)) {
         vkr_context_set_fatal(ctx);

         mtx_unlock(&ctx->ring_mutex);
         vkr_ring_stop(ring);
         mtx_lock(&ctx->ring_mutex);

         vkr_ring_destroy(ring);
      }
   }
   mtx_unlock(&ctx->ring_mutex);

   vkr_context_remove_resource(ctx, res_id);
}

void
vkr_context_on_ring_seqno_update(struct vkr_context *ctx,
                                 uint64_t ring_id,
                                 uint32_t ring_seqno)
{
   mtx_lock(&ctx->wait_ring.mutex);
   if (ctx->wait_ring.id == ring_id && vkr_seqno_ge(ring_seqno, ctx->wait_ring.seqno))
      cnd_signal(&ctx->wait_ring.cond);
   mtx_unlock(&ctx->wait_ring.mutex);
}

bool
vkr_context_get_wait_ring_seqno(struct vkr_context *ctx,
                                uint64_t ring_id,
                                uint32_t *out_seqno)
{
   bool wait_ring = false;
   mtx_lock(&ctx->wait_ring.mutex);
   if (ctx->wait_ring.id == ring_id) {
      wait_ring = true;
      *out_seqno = ctx->wait_ring.seqno;
   }
   mtx_unlock(&ctx->wait_ring.mutex);
   return wait_ring;
}

void
vkr_context_on_ring_fatal(struct vkr_context *ctx)
{
   vkr_context_set_fatal(ctx);

   mtx_lock(&ctx->wait_ring.mutex);
   cnd_signal(&ctx->wait_ring.cond);
   mtx_unlock(&ctx->wait_ring.mutex);
}

bool
vkr_context_wait_ring_seqno(struct vkr_context *ctx,
                            struct vkr_ring *ring,
                            uint64_t ring_seqno)
{
   TRACE_FUNC();

   bool ok = true;

   mtx_lock(&ctx->wait_ring.mutex);
   ctx->wait_ring.id = ring->id;
   ctx->wait_ring.seqno = ring_seqno;
   while (!vkr_context_get_fatal(ctx) && ok &&
          !vkr_seqno_ge(vkr_ring_load_head(ring), ring_seqno)) {
      ok = cnd_wait(&ctx->wait_ring.cond, &ctx->wait_ring.mutex) == thrd_success;
   }
   ctx->wait_ring.id = 0;
   mtx_unlock(&ctx->wait_ring.mutex);

   return ok;
}

static inline const char *
vkr_context_get_name(const struct vkr_context *ctx)
{
   /* ctx->instance_name is the application name while ctx->debug_name is
    * usually the guest process name or the hypervisor name.
    */
   if (ctx->instance_name && ctx->instance_name[0] != '\0')
      return ctx->instance_name;
   if (ctx->debug_name && ctx->debug_name[0] != '\0')
      return ctx->debug_name;
   return "unnamed";
}

static inline void
vkr_context_wait_ring_fini(struct vkr_context *ctx)
{
   cnd_destroy(&ctx->wait_ring.cond);
   mtx_destroy(&ctx->wait_ring.mutex);
}

static bool
vkr_context_wait_ring_init(struct vkr_context *ctx)
{
   if (mtx_init(&ctx->wait_ring.mutex, mtx_plain) != thrd_success)
      return false;

   if (cnd_init(&ctx->wait_ring.cond) != thrd_success) {
      mtx_destroy(&ctx->wait_ring.mutex);
      return false;
   }

   return true;
}

static struct timespec
timespec_add(struct timespec a, struct timespec b)
{
   /* handle only the non-negative case, unless needed. */
   assert(a.tv_sec >= 0 && a.tv_nsec >= 0 && b.tv_sec >= 0 && b.tv_nsec >= 0);

#define NS_PER_SEC 1000000000
   a.tv_sec += b.tv_sec;
   a.tv_nsec += b.tv_nsec;
   if (a.tv_nsec >= NS_PER_SEC) {
      a.tv_sec += 1;
      a.tv_nsec -= NS_PER_SEC;
   }
#undef NS_PER_SEC

   return a;
}

static int
vkr_context_ring_monitor_thread(void *arg)
{
   struct vkr_context *ctx = arg;

   char thread_name[16];
   snprintf(thread_name, ARRAY_SIZE(thread_name), "vkr-ringmon-%d", ctx->ctx_id);
   u_thread_setname(thread_name);

   struct timespec abs_ts;
   int ret = thrd_busy;
   assert(ctx->ring_monitor.started);
   while (ctx->ring_monitor.started) {
      /* only notify at the configured rate, not faster. */
      if (ret == thrd_busy) {
         mtx_lock(&ctx->ring_mutex);
         list_for_each_entry (struct vkr_ring, ring, &ctx->rings, head) {
            if (ring->monitor)
               vkr_ring_set_status_bits(ring, VK_RING_STATUS_ALIVE_BIT_MESA);
         }
         mtx_unlock(&ctx->ring_mutex);

         ret = clock_gettime(CLOCK_REALTIME, &abs_ts);
         if (ret)
            break;

         const uint32_t period_us = ctx->ring_monitor.report_period_us;
         const struct timespec rel_ts = {
            .tv_sec = period_us / 1000000,
            .tv_nsec = (period_us % 1000000) * 1000,
         };
         abs_ts = timespec_add(abs_ts, rel_ts);
      } else if (ret)
         break;

      /* abs_ts is immutable for spurious wakeups */
      mtx_lock(&ctx->ring_monitor.mutex);
      ret = cnd_timedwait(&ctx->ring_monitor.cond, &ctx->ring_monitor.mutex, &abs_ts);
      mtx_unlock(&ctx->ring_monitor.mutex);
   }

   return ret;
}

bool
vkr_context_ring_monitor_init(struct vkr_context *ctx, uint32_t report_period_us)
{
   int ret;
   assert(report_period_us > 0);
   assert(!ctx->ring_monitor.started);

   if (mtx_init(&ctx->ring_monitor.mutex, mtx_plain) != thrd_success)
      goto err_mtx_init;
   if (cnd_init(&ctx->ring_monitor.cond) != thrd_success)
      goto err_cnd_init;

   ctx->ring_monitor.report_period_us = report_period_us;
   ctx->ring_monitor.started = true;
   ret = thrd_create(&ctx->ring_monitor.thread, vkr_context_ring_monitor_thread, ctx);
   if (ret != thrd_success)
      goto err_monitor_thrd_create;

   return true;

err_monitor_thrd_create:
   cnd_destroy(&ctx->ring_monitor.cond);
err_cnd_init:
   mtx_destroy(&ctx->ring_monitor.mutex);
err_mtx_init:
   return false;
}

static void
vkr_context_ring_monitor_fini(struct vkr_context *ctx)
{
   mtx_lock(&ctx->ring_monitor.mutex);
   assert(ctx->ring_monitor.started);
   ctx->ring_monitor.started = false;
   cnd_signal(&ctx->ring_monitor.cond);
   mtx_unlock(&ctx->ring_monitor.mutex);

   thrd_join(ctx->ring_monitor.thread, NULL);

   cnd_destroy(&ctx->ring_monitor.cond);
   mtx_destroy(&ctx->ring_monitor.mutex);
}

void
vkr_context_destroy(struct vkr_context *ctx)
{
   /* TODO Move the entire teardown process to a separate thread so that the main thread
    * cannot get blocked by the vkDeviceWaitIdle upon device destruction.
    */
   list_for_each_entry_safe (struct vkr_ring, ring, &ctx->rings, head) {
      vkr_ring_stop(ring);
      vkr_ring_destroy(ring);
   }
   mtx_destroy(&ctx->ring_mutex);

   vkr_context_wait_ring_fini(ctx);

   if (ctx->ring_monitor.started)
      vkr_context_ring_monitor_fini(ctx);

   vkr_context_log_resource_refs(ctx);

   if (ctx->instance) {
      vkr_log("destroying context %d (%s) with a valid instance", ctx->ctx_id,
              vkr_context_get_name(ctx));

      vkr_instance_destroy(ctx, ctx->instance, false);
   }
   vkr_context_fini_resource_table(ctx);

   _mesa_hash_table_destroy(ctx->object_table, vkr_context_free_object);
   mtx_destroy(&ctx->object_mutex);

   vkr_cs_encoder_fini(&ctx->encoder);
   vkr_cs_decoder_fini(&ctx->decoder);

   vkr_library_unload(&ctx->vulkan_library);

   free(ctx->debug_name);
   free(ctx);
}

static uint32_t
vkr_hash_u64(const void *key)
{
   return XXH32(key, sizeof(uint64_t), 0);
}

static bool
vkr_key_u64_equal(const void *key1, const void *key2)
{
   return *(const uint64_t *)key1 == *(const uint64_t *)key2;
}

void
vkr_context_free_object(struct hash_entry *entry)
{
   struct vkr_object *obj = entry->data;
   free(obj);
}

struct vkr_context *
vkr_context_create(uint32_t ctx_id,
                   uint32_t ctx_flags,
                   vkr_renderer_retire_fence_callback_type cb,
                   size_t debug_len,
                   const char *debug_name)
{
   struct vkr_context *ctx = calloc(1, sizeof(*ctx));
   if (!ctx)
      return NULL;

   bool ret = vkr_library_load(&ctx->vulkan_library);
   if (!ret) {
      free(ctx);
      return NULL;
   }

   ctx->ctx_id = ctx_id;
   ctx->global_resource_ids =
      !!(ctx_flags & VIRGL_RENDERER_CONTEXT_FLAG_GLOBAL_RESOURCE_IDS);
   ctx->retire_fence = cb;
   ctx->debug_name = malloc(debug_len + 1);
   if (!ctx->debug_name)
      goto err_debug_name;

   memcpy(ctx->debug_name, debug_name, debug_len);
   ctx->debug_name[debug_len] = '\0';

   ctx->validate_level = VKR_CONTEXT_VALIDATE_NONE;
   ctx->validate_fatal = false;
   if (VKR_DEBUG(VALIDATE))
      ctx->validate_level = VKR_CONTEXT_VALIDATE_FULL;

#ifdef ENABLE_RENDER_SERVER_WORKER_THREAD
   ctx->on_worker_thread = true;
#else
   ctx->on_worker_thread = false;
#endif

   if (!vkr_context_wait_ring_init(ctx))
      goto err_ctx_wait_ring_init;

   if (mtx_init(&ctx->object_mutex, mtx_plain) != thrd_success)
      goto err_ctx_object_mutex;

   ctx->object_table = _mesa_hash_table_create(NULL, vkr_hash_u64, vkr_key_u64_equal);
   if (!ctx->object_table)
      goto err_ctx_object_table;

   if (!vkr_context_init_resource_table(ctx))
      goto err_ctx_resource_table;

   if (vkr_cs_decoder_init(&ctx->decoder, ctx))
      goto err_cs_decoder_init;

   if (vkr_cs_encoder_init(&ctx->encoder, &ctx->cs_fatal_error))
      goto err_cs_encoder_init;

   vkr_context_init_dispatch(ctx);
   vkr_context_init_proc_table(ctx);

   if (mtx_init(&ctx->ring_mutex, mtx_plain) != thrd_success)
      goto err_ctx_ring_mutex;

   list_inithead(&ctx->rings);

   return ctx;

err_ctx_ring_mutex:
   vkr_cs_encoder_fini(&ctx->encoder);
err_cs_encoder_init:
   vkr_cs_decoder_fini(&ctx->decoder);
err_cs_decoder_init:
   vkr_context_fini_resource_table(ctx);
err_ctx_resource_table:
   _mesa_hash_table_destroy(ctx->object_table, vkr_context_free_object);
err_ctx_object_table:
   mtx_destroy(&ctx->object_mutex);
err_ctx_object_mutex:
   vkr_context_wait_ring_fini(ctx);
err_ctx_wait_ring_init:
   free(ctx->debug_name);
err_debug_name:
   free(ctx);
   return NULL;
}
