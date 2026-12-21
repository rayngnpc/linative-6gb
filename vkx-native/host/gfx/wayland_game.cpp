#include "gfx/wayland_game.h"
#include <SDL3/SDL.h>
#if __has_include(<wayland-client.h>)
#include <wayland-client.h>
#include <cstring>
#include <dlfcn.h>

namespace host::gfx {
namespace {
// No link-time dependency on Wayland for X11-only hosts. Use the same
// client library as SDL. The two content-type interfaces have no events.
struct Client {
    void* lib = dlopen("libwayland-client.so.0", RTLD_NOLOAD | RTLD_NOW | RTLD_LOCAL);
    template<typename T> T get(const char* name) { return lib ? reinterpret_cast<T>(dlsym(lib, name)) : nullptr; }
#define WL_FN(name) decltype(&wl_##name) name = get<decltype(&wl_##name)>("wl_" #name)
    WL_FN(proxy_marshal_flags);
    WL_FN(proxy_create_wrapper);
    WL_FN(proxy_wrapper_destroy);
    WL_FN(proxy_set_queue);
    WL_FN(proxy_add_listener);
    WL_FN(proxy_destroy);
    WL_FN(display_create_queue);
    WL_FN(display_roundtrip_queue);
    WL_FN(event_queue_destroy);
#undef WL_FN
    const wl_interface* registry = get<const wl_interface*>("wl_registry_interface");
    const wl_interface* surface = get<const wl_interface*>("wl_surface_interface");
    wl_message requests[2]{{"destroy", "", nullptr}, {"set_content_type", "u", nullptr}};
    wl_interface content{"wp_content_type_v1", 1, 2, requests, 0, nullptr};
    const wl_interface* args[2]{&content, surface};
    wl_message manager_requests[2]{{"destroy", "", nullptr}, {"get_surface_content_type", "no", args}};
    wl_interface manager{"wp_content_type_manager_v1", 1, 2, manager_requests, 0, nullptr};
    bool ready() const {
        return registry && surface && proxy_marshal_flags && proxy_create_wrapper && proxy_wrapper_destroy &&
               proxy_set_queue && proxy_add_listener && proxy_destroy && display_create_queue && display_roundtrip_queue &&
               event_queue_destroy;
    }
    ~Client() { if (lib) dlclose(lib); }
};
Client& client() { static Client c; return c; }
void global(void* data, wl_registry*, uint32_t id, const char* name, uint32_t version) {
    if (version && !std::strcmp(name, "wp_content_type_manager_v1")) *static_cast<uint32_t*>(data) = id;
}
void removed(void* data, wl_registry*, uint32_t id) {
    if (*static_cast<uint32_t*>(data) == id) *static_cast<uint32_t*>(data) = 0;
}
} // namespace

void* tag_wayland_game(SDL_Window* window) {
    // Creating a second content object is a fatal protocol error. Only issue
    // the request on the SDL version verified not to set it via app metadata.
    if (!window || SDL_GetVersion() != SDL_VERSIONNUM(3, 4, 22)) return nullptr;
    auto id = SDL_GetWindowProperties(window);
    auto* display = static_cast<wl_display*>(SDL_GetPointerProperty(id,SDL_PROP_WINDOW_WAYLAND_DISPLAY_POINTER,nullptr));
    auto* surface = static_cast<wl_surface*>(SDL_GetPointerProperty(id,SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER,nullptr));
    if (!display || !surface) return nullptr;
    auto& c = client();
    if (!c.ready()) return nullptr;
    auto* queue = c.display_create_queue(display);
    if (!queue) return nullptr;
    // Isolate the registry round trip so it cannot dispatch SDL's events.
    auto* wrapper = static_cast<wl_proxy*>(c.proxy_create_wrapper(display));
    wl_proxy* result = nullptr;
    if (wrapper) {
        c.proxy_set_queue(wrapper, queue);
        auto* registry = c.proxy_marshal_flags(wrapper,WL_DISPLAY_GET_REGISTRY,c.registry,1,0,nullptr);
        c.proxy_wrapper_destroy(wrapper);
        if (registry) {
            uint32_t manager_id=0;
            static wl_registry_listener listener{global,removed};
            if (!c.proxy_add_listener(registry,reinterpret_cast<void(**)()>(&listener),&manager_id) &&
                c.display_roundtrip_queue(display,queue)>=0 && manager_id) {
                auto* manager=c.proxy_marshal_flags(registry,WL_REGISTRY_BIND,&c.manager,1,0,manager_id,c.manager.name,1u,nullptr);
                if (manager) {
                    result=c.proxy_marshal_flags(manager,1,&c.content,1,0,nullptr,surface);
                    if (result) {
                        c.proxy_set_queue(result,nullptr);
                        c.proxy_marshal_flags(result,1,nullptr,1,0,3u); // game, committed with the next present
                    }
                    c.proxy_marshal_flags(manager,0,nullptr,1,WL_MARSHAL_FLAG_DESTROY);
                }
            }
            c.proxy_destroy(registry);
        }
    }
    c.event_queue_destroy(queue);
    return result;
}
void untag_wayland_game(void* handle) {
    if (handle) client().proxy_marshal_flags(static_cast<wl_proxy*>(handle),0,nullptr,1,WL_MARSHAL_FLAG_DESTROY);
}
} // namespace host::gfx
#else
namespace host::gfx {
void* tag_wayland_game(SDL_Window*) { return nullptr; }
void untag_wayland_game(void*) {}
}
#endif
