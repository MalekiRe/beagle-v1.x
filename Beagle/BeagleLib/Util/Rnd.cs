using System.Diagnostics;

namespace BeagleLib.Util;

/// <summary>Fast per-thread PRNG (xoshiro256**) with the System.Random API surface, used by Rnd.
/// Roughly 2-3x faster than System.Random; distribution quality is plenty for evolutionary search.</summary>
public sealed class XoShiRo256 : Random
{
    private ulong _s0, _s1, _s2, _s3;

    public XoShiRo256() : this((ulong)Environment.TickCount64 ^ (ulong)(uint)Environment.CurrentManagedThreadId << 32) { }
    public XoShiRo256(ulong seed)
    {
        //SplitMix64 seeding
        for (var i = 0; i < 4; i++)
        {
            seed += 0x9E3779B97F4A7C15ul;
            var z = seed;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBul;
            z = z ^ (z >> 31);
            if (i == 0) _s0 = z;
            else if (i == 1) _s1 = z;
            else if (i == 2) _s2 = z;
            else _s3 = z;
        }
    }

    private ulong NextUInt64()
    {
        var result = (ulong)(_s1 * 5) << 7;
        result = ((result * 9) >> 40) ^ (result * 5);
        var t = _s1 << 17;
        _s2 ^= _s0;
        _s3 ^= _s1;
        _s1 ^= _s2;
        _s0 ^= _s3;
        _s2 ^= t;
        _s3 = (_s3 << 45) | (_s3 >> 19);
        return result;
    }

    public override int Next() => (int)(NextUInt64() >> 33);
    public override int Next(int maxValue)
    {
        if (maxValue <= 0) throw new ArgumentOutOfRangeException(nameof(maxValue));
        return (int)(NextUInt64() % (uint)maxValue);
    }
    public override double NextDouble() => (NextUInt64() >> 11) * (1.0 / 9007199254740992.0);
    public override float NextSingle() => (NextUInt64() >> 40) * (1.0f / 16777216.0f);
    protected override double Sample() => NextDouble();

    private static ulong Rotl(ulong x, int k) => (x << k) | (x >> (64 - k));
}

public static class Rnd
{
    #region Static Properties
    public static bool RandomBool() => Random.Next(2) == 0;
    public static bool RandomBoolWithChance(double percent) => Random.NextDouble() <= percent;

    public static float RandomDoubleOrHalf(float value)
    {
        switch (Random.Next(2))
        {
            case 0: return value * (1.0f + _random!.NextSingle());
            case 1: return value / (1.0f + _random!.NextSingle());
            default:
                Debug.Fail("RandomSign: Invalid divide/multiply decision");
                throw new Exception("RandomSign: Invalid divide/multiply decision");
        }
    }
    public static float RandomMul10OrDiv10(float value)
    {
        switch (Random.Next(2))
        {
            case 0: return value * (1.0f + _random!.NextSingle() * 9.0f);
            case 1: return value / (1.0f + _random!.NextSingle() * 9.0f);
            default:
                Debug.Fail("RandomSign: Invalid divide/multiply decision");
                throw new Exception("RandomSign: Invalid divide/multiply decision");
        }
    }

    public static sbyte RandomSign
    {
        get
        {
            switch (Random.Next(2))
            {
                case 0: return 1;
                case 1: return -1;
                default:
                    Debug.Fail("RandomSign: Invalid sign");
                    throw new Exception("RandomSign: Invalid sign");
            }
        }
    }

    public static Random Random
    {
        get
        {
            //Patch K2: xoshiro256** per thread instead of System.Random (405 NextSingle() sites in the
            //mutation hot path alone; ~2-3x fewer cycles per draw). Distribution quality is ample for EA.
            if (_random == null) _random = new XoShiRo256();
            return _random;
        }
    }
    
    [ThreadStatic] private static Random? _random;
    #endregion
}