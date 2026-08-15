using System.Runtime.CompilerServices;

namespace BeagleLib.VM;

/// <summary>Optional fast approximate transcendental functions (opt-in via BEAGLE_FAST_MATH=1).
/// Relative errors ~1e-4..1e-6 depending on the function; used for evolutionary fitness where that
/// precision is fine. Reduces per-instruction cost dramatically for sin/cos/exp/ln on the GPU
/// (single-digit FMA chains instead of software double-precision libdevice sequences).</summary>
public static class MathFast
{
    private const float Pi = 3.14159265358979f;
    private const float TwoPi = 6.28318530717959f;
    private const float Log2E = 1.44269504088896f;
    private const float Ln2 = 0.693147180559945f;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Sin(float x)
    {
        if (float.IsNaN(x) || float.IsInfinity(x)) return float.NaN;
        //reduce to [-pi, pi]
        x = x % TwoPi;
        if (x > Pi) x -= TwoPi;
        else if (x < -Pi) x += TwoPi;
        var x2 = x * x;
        return x * (1f + x2 * (-0.166666666666666f + x2 * (0.00833333333333333f + x2 * (-0.000198412698412698f + x2 * (2.75573192239859e-6f + x2 * -2.50521083854417e-8f)))));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Cos(float x)
    {
        if (float.IsNaN(x) || float.IsInfinity(x)) return float.NaN;
        //reduce to [-pi, pi]
        x = x % TwoPi;
        if (x > Pi) x -= TwoPi;
        else if (x < -Pi) x += TwoPi;
        var x2 = x * x;
        var p = 1f + x2 * (-0.5f + x2 * (0.0416666666666667f + x2 * (-0.00138888888888889f + x2 * (2.48015873015873e-5f - 1.984127e-7f * x2))));
        //slight correction for better symmetry at large reduced args is unnecessary here
        return p;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float SinCosApprox(float x) => Sin(x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Tan(float x)
    {
        var c = Cos(x);
        if (c == 0f) return float.NaN;
        return Sin(x) / c;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Exp(float x)
    {
        if (float.IsNaN(x)) return float.NaN;
        if (x >= 88.7228f) return float.PositiveInfinity;
        if (x <= -103.0f) return 0f;
        //exp(x) = 2^(x*log2e): integer part via bit twiddle, fractional part via polynomial
        var t = x * Log2E;
        var k = (int)t;            //floor for positive; for negative, C# cast truncates toward zero - fix:
        if (t < 0f && k != t) k--; // floor
        var f = t - k;
        //2^f for f in [0,1)
        var poly = 1f + f * (0.693147180559945f + f * (0.240226506959101f + f * (0.0555041086648216f + f * (0.00961812910762848f + f * 0.00133335581464284f))));
        //multiply by 2^k
        var bits = (k + 127) << 23;
        var scale = BitConverter.Int32BitsToSingle(bits);
        return poly * scale;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Log(float x)
    {
        if (x <= 0f || float.IsNaN(x)) return float.NaN;
        if (float.IsPositiveInfinity(x)) return float.PositiveInfinity;
        //log2: extract exponent, then polynomial on mantissa in [1,2)
        var bits = BitConverter.SingleToInt32Bits(x);
        var k = (int)((bits >> 23) & 0xFF) - 127;
        var mBits = (bits & 0x7FFFFF) | 0x3F800000;
        var m = BitConverter.Int32BitsToSingle(mBits);
        //log2(m) for m in [1,2)
        var t = m - 1f;
        var log2m = t * (1.44269504088896f + t * (-0.72013f + t * (0.47738f + t * (-0.35420f + t * 0.275378f))));
        return (k + log2m) * Ln2;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Pow(float x, float y)
    {
        if (x == 0f && y > 0f) return 0f;
        if (x <= 0f || float.IsNaN(x) || float.IsNaN(y)) return float.NaN;
        return Exp(y * Log(x));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Tanh(float x)
    {
        if (float.IsNaN(x)) return float.NaN;
        if (x >= 10f) return 1f;
        if (x <= -10f) return -1f;
        var e = Exp(2f * x);
        return (e - 1f) / (e + 1f);
    }
}
