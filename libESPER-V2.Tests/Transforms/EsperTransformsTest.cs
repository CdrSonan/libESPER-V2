using System;
using System.Linq;
using libESPER_V2.Core;
using libESPER_V2.Transforms;
using MathNet.Numerics.Distributions;
using MathNet.Numerics.LinearAlgebra;
using MathNet.Numerics.Random;
using MathNet.Numerics.Statistics;
using NUnit.Framework;

namespace libESPER_V2.Tests.Transforms;

[TestFixture]
[TestOf(typeof(EsperTransforms))]
public class EsperTransformsTest
{
    [Test]
    [TestCase(10000, 50, 5, 129, 256)]
    [TestCase(1000, 10, 17, 257, 256)]
    public void Forward_SineInput_ReturnsValid(int length, float wavelength, int nVoiced, int nUnvoiced, int stepSize)
    {
        var waveform = Vector<float>.Build.Dense(length,
            i => (float)Math.Sin(i * 2 * Math.PI / wavelength));
        var config = new EsperAudioConfig((ushort)nVoiced, (ushort)nUnvoiced, stepSize);
        var fwdConfig = new EsperForwardConfig
        {
            PitchOscillatorDamping = null
        };;
        var output = EsperTransforms.Forward(waveform, config, fwdConfig);
        Assert.That(output, Is.Not.Null);
    }
    
    [Test]
    [TestCase(1000, 50, 65, 129, 256)]
    [TestCase(100, 10, 17, 257, 256)]
    public void Inverse_SineInput_ReturnsValid(int length, float pitch, int nVoiced, int nUnvoiced, int stepSize)
    {
        var config = new EsperAudioConfig((ushort)nVoiced, (ushort)nUnvoiced, stepSize);
        var audio = new EsperAudio(length, config);
        audio.SetPitch(Vector<float>.Build.Dense(length, pitch));
        audio.SetVoicedAmps(Matrix<float>.Build.Dense(length, nVoiced, (i, j) => j < 3 ? 1 : 0));
        var (result, phase) = EsperTransforms.Inverse(audio);
        Assert.That(result, Is.Not.Null);
    }

    [Test]
    [TestCase(1000, 50, 65, 129, 256)]
    [TestCase(100, 10, 17, 257, 256)]
    public void Inverse_Approx_SineInput_ReturnsValid(int length, float pitch, int nVoiced, int nUnvoiced, int stepSize)
    {
        var config = new EsperAudioConfig((ushort)nVoiced, (ushort)nUnvoiced, stepSize);
        var audio = new EsperAudio(length, config);
        audio.SetPitch(Vector<float>.Build.Dense(length, pitch));
        audio.SetVoicedAmps(Matrix<float>.Build.Dense(length, nVoiced, (i, j) => j < 3 ? 1 : 0));
        var (result, phase) = EsperTransforms.InverseApprox(audio);
        Assert.That(result, Is.Not.Null);
    }

    [Test]
    [TestCase(9984, 50, 65, 129, 256)]
    [TestCase(1024, 50, 17, 257, 256)]
    public void Loop_SineInput_ReturnsOriginal(int length, int wavelength, int nVoiced, int nUnvoiced, int stepSize)
    {
        var waveform = Vector<float>.Build.Dense(length,
            i => (float)Math.Cos(i * 2 * Math.PI / wavelength));
        var config = new EsperAudioConfig((ushort)nVoiced, (ushort)nUnvoiced, stepSize);
        var fwdConfig = new EsperForwardConfig
        {
            PitchOscillatorDamping = null
        };
        var esperAudio = EsperTransforms.Forward(waveform, config, fwdConfig);
        var (result, phase) = EsperTransforms.Inverse(esperAudio);
        Assert.That(waveform.Count, Is.EqualTo(result.Count));
        for (var i = 0; i < result.Count; i++)
            Assert.That(result[i], Is.EqualTo(waveform[i]).Within(0.33));
    }

    [Test]
    [TestCase(9984, 0.1, 65, 129, 256)]
    [TestCase(9984, 1.0, 65, 129, 256)]
    [TestCase(9984, 10.0, 65, 129, 256)]
    public void Loop_NoiseInput_ReturnsSimilar(int length, double scale, int nVoiced, int nUnvoiced, int stepSize)
    {
        var generator = new MersenneTwister(39, true);
        // MathNet's Build.Dense(size, func) evaluates func in parallel, in non-deterministic
        // order, so RNG draws must happen sequentially beforehand to keep the test reproducible
        var samples = new double[length];
        for (var i = 0; i < length; i++)
            samples[i] = Normal.Sample(generator, 0, scale);
        var waveform = Vector<float>.Build.DenseOfArray(samples.Select(x => (float)x).ToArray());
        var config = new EsperAudioConfig((ushort)nVoiced, (ushort)nUnvoiced, stepSize);
        var fwdConfig = new EsperForwardConfig
        {
            PitchOscillatorDamping = null
        };
        var esperAudio = EsperTransforms.Forward(waveform, config, fwdConfig);
        var (result, phase) = EsperTransforms.Inverse(esperAudio);
        Assert.That(waveform.Count, Is.EqualTo(result.Count));
        Assert.That(result.PointwisePower(2).Mean(), Is.EqualTo(waveform.PointwisePower(2).Mean()).Within(0.3 * waveform.PointwisePower(2).Mean()));
    }

    [Test]
    [TestCase(9984, 50, 65, 129, 256, 8)]
    public void Loop_SineInput_WithNoiseEnvelope_ReturnsOriginal(int length, int wavelength, int nVoiced, int nUnvoiced, int stepSize, int nEnvelope)
    {
        var waveform = Vector<float>.Build.Dense(length,
            i => (float)Math.Cos(i * 2 * Math.PI / wavelength));
        var config = new EsperAudioConfig((ushort)nVoiced, (ushort)nUnvoiced, stepSize, (ushort)nEnvelope);
        var fwdConfig = new EsperForwardConfig
        {
            PitchOscillatorDamping = null
        };
        var esperAudio = EsperTransforms.Forward(waveform, config, fwdConfig);
        var (result, phase) = EsperTransforms.Inverse(esperAudio);
        Assert.That(waveform.Count, Is.EqualTo(result.Count));
        for (var i = 0; i < result.Count; i++)
            Assert.That(result[i], Is.EqualTo(waveform[i]).Within(0.33));
    }

    [Test]
    [TestCase(9984, 65, 129, 256, 8)]
    public void Forward_WithNoiseEnvelope_StoresUnitMeanSquareEnvelope(int length, int nVoiced, int nUnvoiced, int stepSize, int nEnvelope)
    {
        // speech-like input: pitch wobble + noise, so the residual has a non-flat envelope
        var generator = new MersenneTwister(39, true);
        var samples = new double[length];
        for (var i = 0; i < length; i++)
        {
            var t = i / 44100.0;
            var f0 = 110 + 30 * Math.Sin(2 * Math.PI * 3 * t);
            var ph = 2 * Math.PI * f0 * i / 44100.0;
            var v = 0.3 * Math.Sin(ph) + 0.15 * Math.Sin(2 * ph + 0.5) + 0.08 * Math.Sin(3 * ph + 1.0);
            var noiseEnv = (t > 0.3 && t < 0.6) ? 0.5 : 0.05;
            samples[i] = v + noiseEnv * Normal.Sample(generator, 0, 1);
        }
        var waveform = Vector<float>.Build.DenseOfArray(samples.Select(x => (float)x).ToArray());
        var config = new EsperAudioConfig((ushort)nVoiced, (ushort)nUnvoiced, stepSize, (ushort)nEnvelope);
        var fwdConfig = new EsperForwardConfig();
        var esperAudio = EsperTransforms.Forward(waveform, config, fwdConfig);
        var envelope = esperAudio.GetNoiseEnvelope();
        Assert.That(envelope.ColumnCount, Is.EqualTo(nEnvelope));
        for (var i = 0; i < envelope.RowCount; i++)
        {
            var row = envelope.Row(i);
            Assert.That(row.All(x => x >= 0), Is.True);
            // every row is either normalised to unit mean square or flat (all ones)
            Assert.That(row.PointwisePower(2).Mean(), Is.EqualTo(1.0).Within(1e-3));
        }
    }

    [Test]
    [TestCase(9984, 65, 129, 256, 8)]
    public void Loop_SpeechLikeInput_WithNoiseEnvelope_ProducesNoNaN(int length, int nVoiced, int nUnvoiced, int stepSize, int nEnvelope)
    {
        var generator = new MersenneTwister(7, true);
        var samples = new double[length];
        for (var i = 0; i < length; i++)
        {
            var t = i / 44100.0;
            var f0 = 110 + 30 * Math.Sin(2 * Math.PI * 3 * t);
            var ph = 2 * Math.PI * f0 * i / 44100.0;
            var v = 0.3 * Math.Sin(ph) + 0.15 * Math.Sin(2 * ph + 0.5);
            var noiseEnv = (t > 0.3 && t < 0.6) ? 0.5 : 0.05;
            samples[i] = v + noiseEnv * Normal.Sample(generator, 0, 1);
        }
        var waveform = Vector<float>.Build.DenseOfArray(samples.Select(x => (float)x).ToArray());
        var config = new EsperAudioConfig((ushort)nVoiced, (ushort)nUnvoiced, stepSize, (ushort)nEnvelope);
        var esperAudio = EsperTransforms.Forward(waveform, config, new EsperForwardConfig());
        var (result, _) = EsperTransforms.Inverse(esperAudio);
        var (resultApprox, _) = EsperTransforms.InverseApprox(esperAudio);
        Assert.That(result.Count, Is.EqualTo(waveform.Count));
        Assert.That(result.Any(float.IsNaN), Is.False);
        Assert.That(resultApprox.Any(float.IsNaN), Is.False);
        Assert.That(result.PointwisePower(2).Mean(), Is.EqualTo(waveform.PointwisePower(2).Mean()).Within(0.5 * waveform.PointwisePower(2).Mean()));
    }

    [Test]
    [TestCase(9984, 65, 129, 256, 8)]
    public void Loop_WithNoiseEnvelope_ModulatesUnvoicedPower(int length, int nVoiced, int nUnvoiced, int stepSize, int nEnvelope)
    {
        // voiced tone with glottal-cycle-modulated aspiration: noise only during part of each period
        const int period = 441; // 100 Hz at 44.1 kHz
        var generator = new MersenneTwister(11, true);
        var samples = new double[length];
        for (var i = 0; i < length; i++)
        {
            var ph = 2 * Math.PI * i / period;
            var v = 0.5 * Math.Sin(ph) + 0.2 * Math.Sin(2 * ph);
            var frac = (i % period) / (double)period;
            var noiseEnv = frac < 0.6 ? 0.3 : 0.0; // noise during the "open phase" only
            samples[i] = v + noiseEnv * Normal.Sample(generator, 0, 1);
        }
        var waveform = Vector<float>.Build.DenseOfArray(samples.Select(x => (float)x).ToArray());
        var config = new EsperAudioConfig((ushort)nVoiced, (ushort)nUnvoiced, stepSize, (ushort)nEnvelope);
        var esperAudio = EsperTransforms.Forward(waveform, config, new EsperForwardConfig());
        var envelope = esperAudio.GetNoiseEnvelope();
        // the estimated envelope must reflect the modulation: early chunks (open phase) > late chunks
        var meanRow = envelope.Row(0) + envelope.Row(envelope.RowCount / 2) + envelope.Row(envelope.RowCount - 1);
        meanRow /= 3;
        Assert.That(meanRow[0], Is.GreaterThan(meanRow[nEnvelope - 1] * 1.5f));
    }
}