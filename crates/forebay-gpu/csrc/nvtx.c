/* NVTX ranges for forebay (NVTX3 is header-only: with no tool attached every call is a no-op; under
 * nsys, NVTX_INJECTION64_PATH loads the tool and these show on the timeline, domain "forebay"). */
#include <nvtx3/nvToolsExt.h>

static nvtxDomainHandle_t dom;

void forebay_nvtx_init(void) { dom = nvtxDomainCreateA("forebay"); }

void forebay_nvtx_push(const char *name) {
    nvtxEventAttributes_t a = {0};
    a.version = NVTX_VERSION;
    a.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
    a.messageType = NVTX_MESSAGE_TYPE_ASCII;
    a.message.ascii = name;
    nvtxDomainRangePushEx(dom, &a);
}

void forebay_nvtx_pop(void) { nvtxDomainRangePop(dom); }
