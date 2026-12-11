//! The kernels of xpu_model.zig's forward, one field each (resolved in Model.load).
const rt = @import("xpu").rt;

pub const Kernels = struct {
    embed: rt.Kernel,
    embed_tok: rt.Kernel,
    conv_hist: rt.Kernel,
    qmv: rt.Kernel,
    head: rt.Kernel,
    am_part: rt.Kernel,
    am_fin: rt.Kernel,
    pdense: rt.Kernel,
    rms: rt.Kernel,
    pan: rt.Kernel,
    conv: rt.Kernel,
    rope: rt.Kernel,
    vst: rt.Kernel,
    part: rt.Kernel,
    merge: rt.Kernel,
    swiglu: rt.Kernel,
    qkvg: rt.Kernel,
    w13: rt.Kernel,
    rope_store: rt.Kernel,
    pgemm: rt.Kernel,
};
