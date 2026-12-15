using libESPER_V2.Core;
using libESPER_V2.Utils;
using MathNet.Numerics.Distributions;
using MathNet.Numerics.IntegralTransforms;
using MathNet.Numerics.LinearAlgebra;
using MathNet.Numerics.Random;
using MathNet.Numerics.Statistics;

namespace libESPER_V2.Transforms.Internal;

internal static class InverseResolve
{
    public static Vector<float> HanningWindow(int size)
    {
        var middle = (float)size / 2;
        return Vector<float>.Build.Dense(size, (i) => 
            (float)Math.Pow(Math.Cos(Math.PI * (i - middle) / size), 2) / size);
    }
    public static (Vector<float>, float) ReconstructVoiced(EsperAudio audio, float phase)
    {
        var workingPhase = phase;
        var pitch = audio.GetPitch();
        var amplitudes = audio.GetVoicedAmps();
        var phases = audio.GetVoicedPhases();
        var output = Vector<float>.Build.Dense(audio.Length * audio.Config.StepSize, 0);
        for (var i = 0; i < audio.Config.StepSize / 2; i++)
        {
            var components = 
                phases.Row(0) +
                Vector<float>.Build.Dense(audio.Config.NVoiced, (j) => j * workingPhase);
            components.MapIndexedInplace((j, value) => amplitudes[0, j] * (float)Math.Cos(value));
            output[i] = components.Sum();
            if (pitch.First() == 0) continue;
            workingPhase += 2 * (float)Math.PI / pitch.First();
            workingPhase %= 2 * (float)Math.PI;
        }
        for (var i = 0; i < audio.Length - 1; i++)
        {
            for (var j = 0; j < audio.Config.StepSize; j++)
            {
                var currentPitch = pitch[i] + (pitch[i + 1] - pitch[i]) * j / audio.Config.StepSize;
                var currentPhases = Phases.Interpolate(
                    phases.Row(i),
                    phases.Row(i + 1),
                    j / (float)audio.Config.StepSize);
                var currentAmplitudes =
                    amplitudes.Row(i) +
                    (amplitudes.Row(i + 1) - amplitudes.Row(i)) * j / audio.Config.StepSize;
                var components =
                    currentPhases +
                    Vector<float>.Build.Dense(audio.Config.NVoiced, (k) => k * workingPhase);
                components.MapIndexedInplace((k, value) => currentAmplitudes[k] * (float)Math.Cos(value));
                output[audio.Config.StepSize / 2 + i * audio.Config.StepSize + j] = components.Sum();
                if (currentPitch == 0) continue;
                workingPhase += 2 * (float)Math.PI / currentPitch;
                workingPhase %= 2 * (float)Math.PI;
            }
        }
        for (var i = 0; i < audio.Config.StepSize / 2; i++)
        {
            var components =
                phases.Row(audio.Length - 1) +
                Vector<float>.Build.Dense(audio.Config.NVoiced, (j) => j * workingPhase);
            components.MapIndexedInplace((j, value) => amplitudes[audio.Length - 1, j] * (float)Math.Cos(value));
            output[output.Count - audio.Config.StepSize / 2 + i] = components.Sum();
            workingPhase += 2 * (float)Math.PI / pitch.Last();
            workingPhase %= 2 * (float)Math.PI;
        }
        return (output, workingPhase);
    }

    public static (Vector<float>, float) ReconstructVoicedFourier(EsperAudio audio, float phase)
    {
        var pitch = audio.GetPitch();
        var amplitudes = audio.GetVoicedAmps();
        var output = Vector<float>.Build.Dense(audio.Length * audio.Config.StepSize, 0);
        var hannWindow = HanningWindow(2 * audio.Config.StepSize);
        var hannWindowLeft = hannWindow.SubVector(0, audio.Config.StepSize);
        var hannWindowRight = hannWindow.SubVector(audio.Config.StepSize, audio.Config.StepSize);

        var n = audio.Config.NVoiced * 2 - 2;

        var rightOutputSection = Vector<float>.Build.Dense(audio.Config.StepSize, 0);
        for (var i = 0; i < audio.Length; i++)
        {
            var il = i;
            Vector<float> leftOutputSection;
            Vector<float> nextRightOutputSection;
            if (pitch[il] <= 0)
            {
                // no pitch in this frame: no voiced output, phase does not advance
                leftOutputSection = Vector<float>.Build.Dense(audio.Config.StepSize, 0);
                nextRightOutputSection = Vector<float>.Build.Dense(audio.Config.StepSize, 0);
            }
            else
            {
                var rowArr = Vector<float>.Build.Dense(n + 2,
                    j => j % 2 == 0 ? amplitudes[il, j / 2] : 0).ToArray();
                Fourier.InverseReal(rowArr, n);
                rowArr[n] = rowArr[0];
                rowArr[n + 1] = rowArr[1];
                // phase is in radians; coords are positions within the n-sample pitch-sync period
                var coords = Vector<float>.Build.Dense(
                    2 * audio.Config.StepSize,
                    j => (phase / (2 * (float)Math.PI) * n + j * n / pitch[il]) % n);
                phase = (phase + 2 * (float)Math.PI * audio.Config.StepSize / pitch[il]) % (2 * (float)Math.PI);
                if (phase < 0) phase += 2 * (float)Math.PI;
                var outputSection = WhittakerShannon.Interpolate(
                    Vector<float>.Build.DenseOfArray(rowArr),
                    coords);
                leftOutputSection = outputSection.SubVector(
                    0,
                    audio.Config.StepSize).PointwiseMultiply(hannWindowLeft);
                nextRightOutputSection = outputSection.SubVector(
                    audio.Config.StepSize,
                    audio.Config.StepSize).PointwiseMultiply(hannWindowRight);
            }
            output.SetSubVector(
                i * audio.Config.StepSize,
                audio.Config.StepSize,
                rightOutputSection + leftOutputSection);
            rightOutputSection = nextRightOutputSection;
        }
        return (output * (float)(Math.Sqrt(n) * audio.Config.StepSize), phase);
    }

    // Per-sample fundamental phase, accumulated exactly like ReconstructVoiced, so the
    // unvoiced modulation stays locked to the same pitch phase as the voiced part.
    private static Vector<float> PhaseTrack(Vector<float> pitch, int stepSize, float startPhase)
    {
        var total = pitch.Count * stepSize;
        var track = Vector<float>.Build.Dense(total);
        var workingPhase = startPhase;
        var s = 0;
        for (var i = 0; i < stepSize / 2; i++)
        {
            track[s++] = workingPhase;
            if (pitch.First() == 0) continue;
            workingPhase += 2 * (float)Math.PI / pitch.First();
            workingPhase %= 2 * (float)Math.PI;
        }
        for (var i = 0; i < pitch.Count - 1; i++)
        {
            for (var j = 0; j < stepSize; j++)
            {
                var currentPitch = pitch[i] + (pitch[i + 1] - pitch[i]) * j / stepSize;
                track[s++] = workingPhase;
                if (currentPitch == 0) continue;
                workingPhase += 2 * (float)Math.PI / currentPitch;
                workingPhase %= 2 * (float)Math.PI;
            }
        }
        for (var i = 0; i < stepSize / 2; i++)
        {
            track[s++] = workingPhase;
            if (pitch.Last() == 0) continue;
            workingPhase += 2 * (float)Math.PI / pitch.Last();
            workingPhase %= 2 * (float)Math.PI;
        }
        return track;
    }

    // Multiplies the stationary unvoiced reconstruction by the glottal-cycle noise
    // envelope: at every sample the envelope is evaluated at the current position within
    // the pitch period (from the phase track) and interpolated between batch rows.
    private static Vector<float> ApplyNoiseEnvelope(EsperAudio audio, Vector<float> unvoiced, float phase)
    {
        var nEnvelope = audio.Config.NEnvelope;
        if (nEnvelope == 0) return unvoiced;
        var envelope = audio.GetNoiseEnvelope();
        var stepSize = audio.Config.StepSize;
        var total = unvoiced.Count;
        var phaseTrack = PhaseTrack(audio.GetPitch(), stepSize, phase);
        // rows that are all zero (e.g. produced by transforms that don't carry the envelope)
        // are treated as flat so the unvoiced part is not silenced
        var flat = new bool[audio.Length];
        for (var i = 0; i < audio.Length; i++)
            flat[i] = envelope.Row(i).PointwisePower(2).Mean() < 1e-12f;
        var mult = Vector<float>.Build.Dense(total);
        for (var s = 0; s < total; s++)
        {
            int rowA, rowB;
            float t;
            if (s < stepSize / 2)
            {
                rowA = 0; rowB = 0; t = 0;
            }
            else if (s >= total - stepSize / 2)
            {
                rowA = audio.Length - 1; rowB = audio.Length - 1; t = 0;
            }
            else
            {
                var m = s - stepSize / 2;
                rowA = m / stepSize;
                rowB = rowA + 1;
                t = (m % stepSize) / (float)stepSize;
            }
            var p = phaseTrack[s] / (2 * (float)Math.PI);
            p -= MathF.Floor(p);
            var pos = p * nEnvelope;
            var k = (int)pos % nEnvelope;
            var frac = pos - (int)pos;
            var kNext = (k + 1) % nEnvelope;
            float Sample(int row)
            {
                if (flat[row]) return 1f;
                return envelope[row, k] * (1 - frac) + envelope[row, kNext] * frac;
            }
            mult[s] = (1 - t) * Sample(rowA) + t * Sample(rowB);
        }
        return unvoiced.PointwiseMultiply(mult);
    }

    public static Vector<float> ReconstructUnvoiced(EsperAudio audio, int seed, float phase = 0)
    {
        var generator = new MersenneTwister(seed, true);
        var unvoiced = audio.GetUnvoiced();
        var nUnvoiced = audio.Config.NUnvoiced;
        var windowLength = 2 * nUnvoiced - 2;
        // Fill sequentially: MathNet's Build.Dense evaluates its factory in parallel,
        // which would make the seeded RNG draws non-reproducible
        var coeffs = Matrix<double>.Build.Dense(audio.Length, 2 * nUnvoiced);
        for (var i = 0; i < audio.Length; i++)
        for (var j = 0; j < 2 * nUnvoiced; j++)
        {
            var bin = j / 2;
            var mag = unvoiced[i, bin];
            var isRealBin = bin == 0 || bin == nUnvoiced - 1;
            if (j % 2 == 1 && isRealBin)
                coeffs[i, j] = 0.0; // DC and Nyquist bins are real-valued
            else
                // match the bin power (E|c|^2 = mag^2) rather than the mean magnitude
                coeffs[i, j] = Normal.Sample(generator, 0, isRealBin ? mag : mag / Math.Sqrt(2));
        }
        var output = Vector<float>.Build.Dense(audio.Length * audio.Config.StepSize, 0);
        var norm = Vector<float>.Build.Dense(audio.Length * audio.Config.StepSize, 0);
        var offset = audio.Config.StepSize / 2 - nUnvoiced + 1;
        var window = HanningWindow(windowLength);
        for (var i = 0; i < audio.Length; i++)
        {
            var coeffsArr = coeffs.Row(i).ToArray();
            Fourier.InverseReal(coeffsArr, windowLength);
            var index = i * audio.Config.StepSize + offset;
            var count = windowLength;
            var localOffset = 0;
            if (index < 0)
            {
                count += index;
                localOffset -= index;
                index = 0;
            }

            if (index + count > audio.Length * audio.Config.StepSize)
            {
                count = audio.Length * audio.Config.StepSize - index;
            }

            var wave = Vector<float>.Build.Dense(count,
                (j) => window[localOffset + j] * (float)coeffsArr[localOffset + j]);
            var buffer = output.SubVector(index, count);
            output.SetSubVector(index, count, buffer + wave);
            var windowSection = window.SubVector(localOffset, count);
            var normBuffer = norm.SubVector(index, count);
            norm.SetSubVector(index, count, normBuffer + windowSection.PointwisePower(2));
        }
        // unvoiced frames are independent noise, so overlap-add normalises by the sqrt of summed window squares
        var normSqrt = Vector<float>.Build.Dense(norm.Count, i =>
        {
            var s = MathF.Sqrt(norm[i]);
            return s <= 0f ? 1e-30f : s;
        });
        return ApplyNoiseEnvelope(audio, output / normSqrt, phase);
    }
}
