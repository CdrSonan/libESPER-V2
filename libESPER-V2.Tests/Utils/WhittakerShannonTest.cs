using System;
using System.Linq;
using libESPER_V2.Utils;
using MathNet.Numerics.LinearAlgebra;
using NUnit.Framework;

namespace libESPER_V2.Tests.Utils;

[TestFixture]
[TestOf(typeof(WhittakerShannon))]
public class WhittakerShannonTest
{

    [Test]
    public void Interpolate_ReturnsInput_WhenCoordsAreIndices()
    {
        var wave = Vector<float>.Build.DenseOfArray(new float[] { 1f, 2f, 3f });
        var coords = Vector<float>.Build.DenseOfArray(new float[] { 0f, 1f, 2f });

        var result = WhittakerShannon.Interpolate(wave, coords);
        for (var i = 0; i < wave.Count; i++)
            Assert.That(result[i], Is.EqualTo(wave[i]).Within(1e-4));
    }

    [Test]
    public void Interpolate_InterpolatesBetweenPoints()
    {
        var wave = Vector<float>.Build.DenseOfArray(new float[] { 1f, 3f });
        var coords = Vector<float>.Build.DenseOfArray(new float[] { 0.5f });

        var result = WhittakerShannon.Interpolate(wave, coords);

        // The expected value is not trivial; just check it's between the two
        Assert.That(result[0], Is.GreaterThan(1f).And.LessThan(3f));
    }

    [Test]
    public void Interpolate_EmptyWave_ReturnsEmpty()
    {
        var wave = Vector<float>.Build.Dense(0);
        var coords = Vector<float>.Build.DenseOfArray(new float[] { 0f, 1f });

        var result = WhittakerShannon.Interpolate(wave, coords);

        Assert.That(result.Count, Is.EqualTo(coords.Count));
        Assert.That(result.All(x => x == 0f), Is.True);
    }

    [Test]
    public void Interpolate_EmptyCoords_ReturnsEmpty()
    {
        var wave = Vector<float>.Build.DenseOfArray(new float[] { 1f, 2f, 3f });
        var coords = Vector<float>.Build.Dense(0);

        var result = WhittakerShannon.Interpolate(wave, coords);

        Assert.That(result.Count, Is.EqualTo(0));
    }

    [Test]
    public void Resample_Downsample_RemovesContentAboveNewNyquist()
    {
        // bin 48 of 64 samples = 0.75 cycles/sample, above the Nyquist of a 16-sample grid (0.5)
        var wave = Vector<float>.Build.Dense(64, i => (float)Math.Sin(2 * Math.PI * 48 * i / 64));

        var result = WhittakerShannon.Resample(wave, 16);

        Assert.That(result.Count, Is.EqualTo(16));
        Assert.That(result.All(x => Math.Abs(x) < 1e-4), Is.True);
    }

    [Test]
    public void Resample_Downsample_PreservesContentBelowNewNyquist()
    {
        // bin 4 of 64 samples = 0.0625 cycles/sample, below the Nyquist of a 16-sample grid
        var wave = Vector<float>.Build.Dense(64, i => (float)Math.Sin(2 * Math.PI * 4 * i / 64));

        var result = WhittakerShannon.Resample(wave, 16);

        // sinc interpolation is exact at integer coordinates: result[j] == wave[4*j]
        for (var j = 0; j < 16; j++)
            Assert.That(result[j], Is.EqualTo(wave[4 * j]).Within(1e-4));
    }

    [Test]
    public void Resample_Upsample_PreservesContent()
    {
        var wave = Vector<float>.Build.Dense(16, i => (float)Math.Sin(2 * Math.PI * 2 * i / 16));

        var result = WhittakerShannon.Resample(wave, 64);

        Assert.That(result.Count, Is.EqualTo(64));
        // sinc interpolation is exact at integer coordinates: result[4*k] == wave[k]
        for (var k = 0; k < 16; k++)
            Assert.That(result[4 * k], Is.EqualTo(wave[k]).Within(1e-4));
    }
}