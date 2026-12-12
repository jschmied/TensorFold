//! The official 4.3-3B text checkpoints admitted by the GB10 recipe: the BF16 release and the INT4 release.
const std = @import("std");
const pq = @import("core").quant.pack_quantized;
/// Why an admission refused, filled by `admit`.
pub const Why = pq.Why;

pub const hidden = 3072;
pub const intermediate = 10752;
pub const physical_layers = 22;
pub const passes = 2;
pub const heads = 48;
pub const kv_heads = 8;
pub const head_dim = 128;
pub const q_width = heads * head_dim;
pub const kv_width = kv_heads * head_dim;
pub const vocab = 166144;
pub const context_limit = 8192;
pub const theta = 120000000;
pub const eps: f32 = 1e-5;
/// Each physical layer's projections, in the loader's order.
pub const projections = [_][]const u8{
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj",    "mlp.up_proj",      "mlp.down_proj",
};
/// The INT4 release's effective split over all 154 projections, as the loader resolves each one.
pub const int4_modules = 121;
pub const int8_modules = 33;

const Contract = struct {
    architectures: []const []const u8,
    model_type: []const u8,
    torch_dtype: []const u8,
    hidden_act: []const u8,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    num_loops: usize,
    loop_loss_weights: []const f32,
    pretraining_tp: usize,
    head_dim: usize,
    kv_channels: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    rope_theta: f64,
    rope_scaling: ?std.json.Value,
    rms_norm_eps: f32,
    tie_word_embeddings: bool,
    skip_loop_final_norm: bool,
    attention_bias: bool,
    quantization_config: ?std.json.Value = null,
};

/// How the projections are stored: BF16, or the INT4 release's compressed-tensors int4 g32 with int8 g128 modules.
pub const Storage = union(enum) {
    bf16,
    pack_quantized: pq.Config,

    pub fn deinit(s: *Storage) void {
        if (s.* == .pack_quantized) s.pack_quantized.deinit();
    }

    /// `module`'s scheme, null for a module stored BF16.
    pub fn schemeOf(s: *const Storage, module: []const u8) ?pq.Scheme {
        return switch (s.*) {
            .bf16 => null,
            .pack_quantized => |*c| c.schemeOf(module),
        };
    }
};

pub fn admit(a: std.mem.Allocator, json: []const u8, why: *pq.Why) !Storage {
    const parsed = std.json.parseFromSlice(Contract, a, json, .{ .ignore_unknown_fields = true }) catch |err|
        return if (err == error.OutOfMemory) err else error.BadNanbeigeConfig;
    defer parsed.deinit();
    const c = parsed.value;
    const eq = std.mem.eql;
    if (!eq(u8, c.torch_dtype, "bfloat16")) return error.NanbeigeRequiresBf16;
    if (!eq(u8, c.model_type, "nanbeige") or c.architectures.len != 1 or
        !eq(u8, c.architectures[0], "NanbeigeForCausalLM") or !eq(u8, c.hidden_act, "silu") or
        c.hidden_size != hidden or c.intermediate_size != intermediate or c.num_hidden_layers != physical_layers or
        c.num_attention_heads != heads or c.num_key_value_heads != kv_heads or c.num_loops != passes or
        c.loop_loss_weights.len != 0 or c.pretraining_tp != 1 or c.kv_channels != head_dim or
        c.head_dim != head_dim or c.vocab_size != vocab or c.max_position_embeddings != 524288 or
        c.rope_theta != theta or c.rope_scaling != null or c.rms_norm_eps != eps or
        c.tie_word_embeddings or c.skip_loop_final_norm or c.attention_bias)
        return error.UnsupportedNanbeigeConfig;
    const q = c.quantization_config orelse return .bf16;
    if (q != .object) return error.NanbeigeQuantization;
    var p = try pq.quantization(a, q.object, why) orelse {
        const method = q.object.get("quant_method") orelse .null;
        why.set("quantization_config.quant_method: {s}", .{if (method == .string) method.string else "not a name"});
        return error.NanbeigeQuantization;
    };
    errdefer p.deinit();
    try release(&p, why);
    return .{ .pack_quantized = p };
}

/// The INT4 release's own layout: int4 g32 asymmetric for every Linear, int8 g128 symmetric for named modules.
fn release(p: *const pq.Config, why: *pq.Why) !void {
    if (p.ignore.len != 2 or !p.ignored("lm_head") or !p.ignored("model.embed_tokens")) {
        why.set("quantization_config.ignore: {d} names, expected lm_head and model.embed_tokens", .{p.ignore.len});
        return error.NanbeigeQuantization;
    }
    var linear = false;
    for (p.groups) |g| {
        const want = if (g.linear) pq.int4_g32_asym else pq.int8_g128_sym;
        if (!g.scheme.eql(want) or (g.linear and g.names.len != 0)) {
            why.set("a group of int{d} g{d} {s}, expected int4 g32 asymmetric for Linear, int8 g128 symmetric by name", .{
                g.scheme.bits, g.scheme.group, if (g.scheme.symmetric) "symmetric" else "asymmetric",
            });
            return error.NanbeigeQuantization;
        }
        linear = linear or g.linear;
    }
    if (!linear) {
        why.set("quantization_config.config_groups: no group targets Linear", .{});
        return error.NanbeigeQuantization;
    }
    var int8: usize = 0;
    for (0..physical_layers) |i| for (projections) |part| {
        var name: [64]u8 = undefined;
        const module = std.fmt.bufPrint(&name, "model.layers.{d}.{s}", .{ i, part }) catch unreachable;
        if (p.schemeOf(module).?.bits == 8) int8 += 1;
    };
    if (int8 != int8_modules) {
        why.set("quantization_config.config_groups: {d} int4 g32 and {d} int8 g128 projections, the release has {d} and {d}", .{
            physical_layers * projections.len - int8, int8, int4_modules, int8_modules,
        });
        return error.NanbeigeQuantization;
    }
}

/// config.json's storage, refused by name before any weight is read; the reason is logged.
pub fn read(a: std.mem.Allocator, io: std.Io, dir: []const u8) !Storage {
    const path = try std.fs.path.join(a, &.{ dir, "config.json" });
    defer a.free(path);
    const json = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
    defer a.free(json);
    var why: pq.Why = .{};
    return admit(a, json, &why) catch |err| {
        if (why.len > 0) std.log.err("Nanbeige4.3-3B: {s}", .{why.text()});
        return err;
    };
}
