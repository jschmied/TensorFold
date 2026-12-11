//! DFlash2 CUDA host tests that need a fake driver, kept apart so cuda_dflash2.zig stays one job.
const std = @import("std");
const cuda = @import("cuda");
const engine = @import("loop_engine.zig");
const cfg = @import("cuda_dflash2_config.zig");
const dflash2 = @import("cuda_dflash2.zig");

test "DFlash2 CUDA reserved lane initializes every retained K and V byte on its consuming stream" {
    const Probe = struct {
        const abi = cuda.abi;
        var next: u64 = 4096;
        var calls: usize = 0;
        var frees: usize = 0;
        var fail_at: usize = 0;
        var pending: bool = false;
        var pointers: [2 * cfg.layers_n]u64 = undefined;
        var sizes: [2 * cfg.layers_n]usize = undefined;
        var streams: [2 * cfg.layers_n]abi.Stream = undefined;
        var values: [2 * cfg.layers_n]u8 = undefined;
        fn alloc(ptr: *abi.DevicePtr, n: usize) callconv(.c) abi.Result {
            ptr.* = next;
            next += n;
            return 0;
        }
        fn free(_: abi.DevicePtr) callconv(.c) abi.Result {
            std.debug.assert(!pending);
            frees += 1;
            return 0;
        }
        fn fill(ptr: abi.DevicePtr, value: u8, n: usize, stream: abi.Stream) callconv(.c) abi.Result {
            pointers[calls] = ptr;
            sizes[calls] = n;
            streams[calls] = stream;
            values[calls] = value;
            calls += 1;
            if (calls == fail_at) return abi.error_not_ready;
            pending = true;
            return 0;
        }
        fn sync(_: abi.Stream) callconv(.c) abi.Result {
            pending = false;
            return 0;
        }
    };
    Probe.next = 4096;
    Probe.calls = 0;
    Probe.frees = 0;
    Probe.fail_at = 0;
    Probe.pending = false;
    var driver: cuda.Driver = undefined;
    driver.api.cuMemAlloc_v2 = Probe.alloc;
    driver.api.cuMemFree_v2 = Probe.free;
    driver.api.cuMemsetD8Async = Probe.fill;
    driver.api.cuStreamSynchronize = Probe.sync;
    var target: engine.Model = undefined;
    target.d = &driver;
    var d: dflash2.Drafter = undefined;
    d.target = &target;
    d.s = .{ .d = &driver, .handle = @ptrFromInt(16) };
    d.reserved = 0;
    d.lanes = @splat(null);
    try d.reserve(1);
    defer d.lanes[0].?.deinit();
    try std.testing.expectEqual(@as(usize, 2 * cfg.layers_n), Probe.calls);
    for (d.lanes[0].?.k, d.lanes[0].?.v, 0..) |key, value, i| {
        for ([_]cuda.DeviceBuffer{ key, value }, 0..) |buffer, j| {
            const at = 2 * i + j;
            try std.testing.expectEqual(buffer.ptr, Probe.pointers[at]);
            try std.testing.expectEqual(buffer.len, Probe.sizes[at]);
            try std.testing.expectEqual(d.s.handle, Probe.streams[at]);
            try std.testing.expectEqual(@as(u8, 0), Probe.values[at]);
        }
    }
    Probe.calls = 0;
    Probe.fail_at = 2;
    try std.testing.expectError(error.NotReady, dflash2.Lane.init(&driver, d.s));
    try std.testing.expectEqual(@as(usize, 2 * cfg.layers_n), Probe.frees);
    try std.testing.expect(!Probe.pending);
}
