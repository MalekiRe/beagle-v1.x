using System;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Diagnostics;
using BeagleLib.Engine.FitFunc;
using BeagleLib.Util;
using BeagleLib.VM;
using BeagleLib.Util;
using ILGPU;
using ILGPU.Runtime;
using ILGPU.Runtime.Cuda;
using Command = BeagleLib.VM.Command;

namespace Run;

//Raw-PTX dev harness: loads hand-written PTX (entry beagle_raw), runs fixed tiny data, compares to a
//C# CPU reference, optionally benchmarks launch throughput. CLI: RawPTXDev=<path.ptx>
[System.Diagnostics.CodeAnalysis.SuppressMessage("Style", "IDE1006")]
public static class RawPTXDev
{
    private const int Exps = 512;
    private static readonly Command[][] Scripts = {
        new[] { new Command(OpEnum.Load, 0), new Command(OpEnum.Const, 2f), new Command(OpEnum.Mul), new Command(OpEnum.Const, 1f), new Command(OpEnum.Sub) },
        new[] { new Command(OpEnum.Load, 0), new Command(OpEnum.Dup), new Command(OpEnum.Mul), new Command(OpEnum.Sin), new Command(OpEnum.Const, 0.5f), new Command(OpEnum.Mul) },
        new[] { new Command(OpEnum.Load, 0), new Command(OpEnum.Dup), new Command(OpEnum.Mul), new Command(OpEnum.Dup), new Command(OpEnum.Mul), new Command(OpEnum.Sqrt), new Command(OpEnum.Tanh), new Command(OpEnum.Const, 2f), new Command(OpEnum.Mul), new Command(OpEnum.Exp), new Command(OpEnum.Const, 1f), new Command(OpEnum.Add), new Command(OpEnum.Ln) },
        new[] { new Command(OpEnum.Load, 0), new Command(OpEnum.Const, 3f), new Command(OpEnum.Pow), new Command(OpEnum.Cos), new Command(OpEnum.Const, 2f), new Command(OpEnum.Div) },
        new[] { new Command(OpEnum.Load, 0), new Command(OpEnum.Copy, 0), new Command(OpEnum.Paste, 0), new Command(OpEnum.Add), new Command(OpEnum.Const, 1.5f), new Command(OpEnum.Mul) },
        new[] { new Command(OpEnum.Load, 0), new Command(OpEnum.Sign), new Command(OpEnum.Square), new Command(OpEnum.Cube), new Command(OpEnum.Const, 0.5f), new Command(OpEnum.Add), new Command(OpEnum.Cbrt) },
        new[] { new Command(OpEnum.Load, 0), new Command(OpEnum.Const, 0.5f), new Command(OpEnum.Mul), new Command(OpEnum.Arctan), new Command(OpEnum.Load, 0), new Command(OpEnum.Const, 0.5f), new Command(OpEnum.Mul), new Command(OpEnum.Arcsin), new Command(OpEnum.Add), new Command(OpEnum.Const, 2f), new Command(OpEnum.Mul) },
        new[] { new Command(OpEnum.Load, 0), new Command(OpEnum.Tan), new Command(OpEnum.Load, 1), new Command(OpEnum.Swap), new Command(OpEnum.Const, 3f), new Command(OpEnum.Div), new Command(OpEnum.Dup), new Command(OpEnum.Mul) },
    };

    public static int Run(string ptxPath, int benchRepeats = 0)
    {
        var ptx = File.ReadAllText(ptxPath);
        for (var si = 0; si < Scripts.Length; si++) Console.WriteLine("SCRIPT " + si + ": " + string.Join(",", Scripts[si].Select(c => c.Operation.ToString())));
        var n = Scripts.Length;
        foreach (var a in System.Environment.GetCommandLineArgs()) if (a.StartsWith("maxn=")) n = int.Parse(a.Substring(5));
        var inputs = new float[Exps*2];          // ic = 2
        var correct = new float[Exps];
        var rnd = new Random(1234);
        for (var e = 0; e < Exps; e++) { inputs[e*2] = 1f + (float)(rnd.NextDouble()); inputs[e*2+1] = 0f; var cx = inputs[e*2]; correct[e] = (float)Math.Pow(cx, 3.0); }

        // CPU reference (std or corr)
        var perfect = false;
        foreach (var a in System.Environment.GetCommandLineArgs()) if (a == "perfect") perfect = true;
        var fitMode = 0;
        foreach (var a in System.Environment.GetCommandLineArgs()) if (a.StartsWith("fit=")) fitMode = int.Parse(a.Substring(4));
        if (perfect && fitMode == 1)
        {
            for (var e = 0; e < Exps; e++)
            {
                if (e % 2 == 0) { correct[e] = float.NaN; continue; }
                try { correct[e] = new CodeMachine().RunCommands(new[] { inputs[e*2], inputs[e*2+1] }, Scripts[0]); }
                catch { correct[e] = (float)(rnd.NextDouble()*2-1); }
            }
                Console.WriteLine("perfect-mode: corrects = S0 outputs, half set to NaN");
        }
        var fit = new StdFitFunc();
        var cpu = new int[n];
        for (var o = 0; o < n; o++)
        {
            if (fitMode == 1)
            {
                int cnt = 0, mis = 0;
                double sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
                for (var e = 0; e < Exps; e++)
                {
                    float outv;
                    try { outv = new CodeMachine().RunCommands(new[] { inputs[e*2], inputs[e*2+1] }, Scripts[o]); }
                    catch (System.Exception ex) { Console.WriteLine($"CPU script {o} exp {e} ex={ex}"); return 3; }
                    var v = outv.IsValidNumber(); var cv2 = correct[e].IsValidNumber();
                    if (v && cv2) { cnt++; sx += outv; sy += correct[e]; sxx += outv*outv; sxy += outv*correct[e]; syy += correct[e]*correct[e]; }
                    else if (v != cv2) mis++;
                }
                double r2 = 0;
                if (cnt > 0)
                {
                    double invN = 1.0/cnt;
                    double covXY = sxy - sx*sy*invN;
                    double covXX = sxx - sx*sx*invN;
                    double covYY = syy - sy*sy*invN;
                    double den = covXX*covYY;
                    if (den != 0) r2 = (covXY*covXY)/den;
                    if (r2<0) r2=0; if (r2>1) r2=1;
                    cpu[o] = (int)(BConfig.MaxScore * (Exps - (cnt+mis)) * r2*r2) - BConfig.MaxScore * (mis - (Exps-cnt-mis));
                }
                else cpu[o] = -BConfig.MaxScore * Exps;
            }
            else
            {
                var sum = 0;
                for (var e = 0; e < Exps; e++)
                {
                    float outv;
                    try { outv = new CodeMachine().RunCommands(new[] { inputs[e*2], inputs[e*2+1] }, Scripts[o]); }
                    catch (System.Exception ex) { Console.WriteLine($"CPU script {o} exp {e} ex={ex}"); return 3; }
                    var v = outv.IsValidNumber(); var cv2 = correct[e].IsValidNumber();
                    sum += v && cv2 ? fit.FitFunction(outv, correct[e]) : fit.FitFunctionIfInvalid(v, cv2);
                }
                cpu[o] = sum;
            }
        }

        using var ctx = Context.Create(b => b.Cuda());
        using var acc = ctx.Devices.First(d => d.AcceleratorType == AcceleratorType.Cuda).CreateAccelerator(ctx);

        var api = CudaAPI.CurrentAPI;
        // build flat commands
        var ops = new uint[256]; var vals = new float[256]; var starts = new int[n + 1]; var ci = 0;
        for (var o = 0; o < n; o++) { starts[o] = ci; foreach (var c in Scripts[o]) { ops[ci] = (uint)c.Operation; vals[ci] = c.ConstValue; ci++; } }
        starts[n] = ci;

        IntPtr dOps = IntPtr.Zero, dVals = IntPtr.Zero, dStarts = IntPtr.Zero, dInputs = IntPtr.Zero, dCorr = IntPtr.Zero, dRew = IntPtr.Zero, dHalf = IntPtr.Zero;
        api.AllocateMemory(out dOps, (IntPtr)(ops.Length * 4));
        api.AllocateMemory(out dVals, (IntPtr)(vals.Length * 4));
        api.AllocateMemory(out dStarts, (IntPtr)(starts.Length * 4));
        api.AllocateMemory(out dInputs, (IntPtr)(inputs.Length * 4));
        api.AllocateMemory(out dCorr, (IntPtr)(correct.Length * 4));
        api.AllocateMemory(out dRew, (IntPtr)(n * 64 * 4));
        api.AllocateMemory(out dHalf, (IntPtr)4);
        var st = acc.DefaultStream;
        GCHandle h_ops = GCHandle.Alloc(ops, GCHandleType.Pinned); api.MemcpyAsync(dOps, h_ops.AddrOfPinnedObject(), (IntPtr)(ops.Length * 4), st);
        GCHandle h_vals = GCHandle.Alloc(vals, GCHandleType.Pinned); api.MemcpyAsync(dVals, h_vals.AddrOfPinnedObject(), (IntPtr)(vals.Length * 4), st);
        GCHandle h_st = GCHandle.Alloc(starts, GCHandleType.Pinned); api.MemcpyAsync(dStarts, h_st.AddrOfPinnedObject(), (IntPtr)(starts.Length * 4), st);
        GCHandle h_in = GCHandle.Alloc(inputs, GCHandleType.Pinned); api.MemcpyAsync(dInputs, h_in.AddrOfPinnedObject(), (IntPtr)(inputs.Length * 4), st);
        GCHandle h_cr = GCHandle.Alloc(correct, GCHandleType.Pinned); api.MemcpyAsync(dCorr, h_cr.AddrOfPinnedObject(), (IntPtr)(correct.Length * 4), st);
        GCHandle h_hd = GCHandle.Alloc(new int[1], GCHandleType.Pinned); api.Memset(dHalf, 0, (IntPtr)4, st);

        string errLog = "";
        IntPtr mod = IntPtr.Zero;
        api.LoadModule(out mod, ptx, out errLog);
        if (mod == IntPtr.Zero) { Console.WriteLine("PTX LOAD FAILED:\n" + errLog); return 2; }
        api.GetModuleFunction(out var fn, mod, "beagle_raw");

        // kernel params: 12 values => aligned slab + pointer array
        var slabSize = 12 * 8;
        var slab = Marshal.AllocHGlobal(slabSize);   // u64 slots
        var ptrs = new IntPtr[12];
        void Put(int idx, ulong value) { Marshal.WriteInt64(slab, idx * 8, (long)value); ptrs[idx] = IntPtr.Add(slab, idx * 8); }
        Put(0, (ulong)Exps); Put(1, (ulong)dStarts.ToInt64()); Put(2, (ulong)dOps.ToInt64()); Put(3, (ulong)dVals.ToInt64());
        Put(4, (ulong)ci); Put(5, (ulong)dInputs.ToInt64()); Put(6, 2ul); Put(7, (ulong)dCorr.ToInt64());
        Put(8, (ulong)dRew.ToInt64()); Put(9, 0ul); Put(10, (ulong)dHalf.ToInt64()); Put(11, (ulong)fitMode); // fit=0 std
        GCHandle hArgArr = GCHandle.Alloc(ptrs, GCHandleType.Pinned);
        var argsPtr = hArgArr.AddrOfPinnedObject();

        const int SharedBytes = 0;
        api.LaunchKernel(fn, n, 1, 1, 64, 1, 1, SharedBytes, IntPtr.Zero, argsPtr, IntPtr.Zero);
        acc.Synchronize();

        var gpu = new int[n * 64];
        GCHandle h_gpu = GCHandle.Alloc(gpu, GCHandleType.Pinned);
        api.MemcpyAsync(h_gpu.AddrOfPinnedObject(), dRew, (IntPtr)(n * 64 * 4), st);
        acc.Synchronize();

        Console.WriteLine("sum64=" + gpu.Take(64).Sum());
        for (var o = 0; o < n; o++) Console.WriteLine($"org {o}: cpu={cpu[o]} gpu={gpu[o]} diff={Math.Abs(cpu[o]-gpu[o])}");
        // per-thread partial comparison for org 0 (thread t handles exps ≡ t mod 64)
        var cpuPartial = new int[64];
        for (var o = 0; o < 1; o++)
            for (var e = 0; e < Exps; e++)
            {
                float outv;
                try { outv = new CodeMachine().RunCommands(new[] { inputs[e*2], inputs[e*2+1] }, Scripts[o]); }
                catch (System.Exception ex) { Console.WriteLine($"CPU script {o} exp {e}: x={inputs[e]} ex={ex}"); return 3; }
                var v = outv.IsValidNumber(); var cv = correct[e].IsValidNumber();
                cpuPartial[e % 64] += v && cv ? fit.FitFunction(outv, correct[e]) : fit.FitFunctionIfInvalid(v, cv);
            }
        long diffSum = 0; int mismatchThreads = 0;
        for (var t = 0; t < 64; t++) { var d = Math.Abs(cpuPartial[t] - gpu[t]); diffSum += d; if (d != 0) mismatchThreads++; }
        Console.WriteLine($"org0 per-thread: mismatched={mismatchThreads}/64 totalDiff={diffSum}");
        Console.WriteLine("t: cpu/gpu pairs (first 16)" + string.Join(" ", Enumerable.Range(0, 16).Select(t => $"{t}:{cpuPartial[t]}/{gpu[t]}")));

        if (benchRepeats > 0)
        {
            var sw = Stopwatch.StartNew();
            for (var i = 0; i < benchRepeats; i++) api.LaunchKernel(fn, n, 1, 1, 64, 1, 1, SharedBytes, IntPtr.Zero, argsPtr, IntPtr.Zero);
            acc.Synchronize();
            sw.Stop();
            Console.WriteLine($"launches={benchRepeats} totalMs={sw.Elapsed.TotalMilliseconds:0.0}");
        }
        return 0;
    }
}
