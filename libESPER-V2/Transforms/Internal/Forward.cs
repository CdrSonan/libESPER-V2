using MathNet.Numerics;
using MathNet.Numerics.IntegralTransforms;
using MathNet.Numerics.LinearAlgebra;
using libESPER_V2.Utils;
using MathNet.Numerics.Statistics;

namespace libESPER_V2.Transforms.Internal;

internal static class PitchSyncWave
{
    public static Matrix<float> ConvertTo(Vector<float> wave, PitchDetection pitchDetection, int n)
    {
        var markers = pitchDetection.PitchMarkers(null);
        var sections = markers.Count - 1;
        var result = Matrix<float>.Build.Dense(markers.Count - 1, n, 0);
        for (var i = 0; i < sections; i++)
        {
            var start = markers[i];
            var count = markers[i + 1] - markers[i];
            var section = wave.SubVector(start, count);
            var resampled = WhittakerShannon.Resample(section, n);
            result.SetRow(i, resampled);
        }

        return result;
    }
}

internal static class PitchSyncFourierCoeffs
{
    public static Matrix<Complex32> ConvertTo(Matrix<float> pitchSyncWave)
    {
        var n = pitchSyncWave.ColumnCount;
        var extension = Matrix<float>.Build.Dense(pitchSyncWave.RowCount, 2, 0);
        float[][] coeffs = pitchSyncWave.Append(extension).ToRowArrays();
        for (var i = 0; i < pitchSyncWave.RowCount; i++)
            Fourier.ForwardReal(coeffs[i], n, FourierOptions.NoScaling);
        var result = Matrix<Complex32>.Build.Dense(
            pitchSyncWave.RowCount,
            n / 2 + 1,
            (i, j) =>
            {
                // DC and Nyquist bins are not mirrored in a real FFT, so they need half the scale
                var scale = (j == 0 || j == n / 2 ? 1f : 2f) / n;
                return new Complex32(coeffs[i][2 * j] * scale, coeffs[i][2 * j + 1] * scale);
            });
        return result;
    }

    public static Matrix<Complex32> SmoothCoeffs(
        Matrix<Complex32> fourierCoeffs,
        double processNoiseVariance = 0.01,
        double measurementNoiseVariance = 0.1,
        double robustThreshold = 2.5,
        double scaleForgettingFactor = 0.05,
        double initialVarianceMultiplier = 1,
        double initialObsStdMultiplier = 0.5)
    {
        static float MedianOfThree(float a, float b, float c)
        {
            if (a > b) (a, b) = (b, a);
            if (b > c) (b, c) = (c, b);
            if (a > b) (a, b) = (b, a);
            return b;
        }

        var smoothedCoeffs = fourierCoeffs.Clone();

        for (var i = 1; i < fourierCoeffs.RowCount - 1; i++)
        {
            var medianVector = Vector<Complex32>.Build.Dense(
                fourierCoeffs.ColumnCount,
                j =>
                {
                    var previous = fourierCoeffs[i - 1, j];
                    var current = fourierCoeffs[i, j];
                    var next = fourierCoeffs[i + 1, j];

                    return new Complex32(
                        MedianOfThree(previous.Real, current.Real, next.Real),
                        MedianOfThree(previous.Imaginary, current.Imaginary, next.Imaginary));
                });

            smoothedCoeffs.SetRow(i, medianVector);
        }

        return smoothedCoeffs;
    }
}

internal static class UnvoicedAnalysis
{
    private static Matrix<float> PitchSyncWaveFromCoeffs(Matrix<Complex32> fourierCoeffs)
    {
        var lastBin = fourierCoeffs.ColumnCount - 1;
        var realCoeffs = Matrix<float>.Build.Dense(
            fourierCoeffs.RowCount,
            fourierCoeffs.ColumnCount * 2,
            (i, j) =>
            {
                var bin = j / 2;
                if (j % 2 == 1) return fourierCoeffs[i, bin].Imaginary;
                // DC and Nyquist bins are stored at half scale; double them for the inverse transform
                return fourierCoeffs[i, bin].Real * (bin == 0 || bin == lastBin ? 2f : 1f);
            });
        float[][] coeffs = realCoeffs.ToRowArrays();
        var n = fourierCoeffs.ColumnCount * 2 - 2;
        for (var i = 0; i < fourierCoeffs.RowCount; i++) Fourier.InverseReal(coeffs[i], n, FourierOptions.NoScaling);
        var result = Matrix<float>.Build.Dense(
            fourierCoeffs.RowCount,
            n,
            (i, j) => coeffs[i][j] / 2);
        return result;
    }

    private static (Vector<float>, bool[], bool[]) WaveFromPitchSyncWave(Matrix<float> pitchSyncWave, PitchDetection pitchDetection,
        int length)
    {
        var markers = pitchDetection.PitchMarkers(null);
        var pitchSyncValidity = pitchDetection.Validity(null);
        var sections = markers.Count - 1;
        var result = Vector<float>.Build.Dense(length, 0);
        var coverage = new bool[length];
        var validity = Enumerable.Repeat(true, length).ToArray();
        for (var i = 0; i < sections; i++)
        {
            var start = markers[i];
            var count = markers[i + 1] - markers[i];
            var section = pitchSyncWave.Row(i);
            var previousSection = pitchSyncWave.Row(i == 0 ? i : i - 1);
            var nextSection = pitchSyncWave.Row(i == sections - 1 ? sections - 1 : i + 1);
            var fadeDenom = Math.Max(section.Count - 1, 1);
            section.MapIndexedInplace((j, val) => (val + previousSection[j] * (1 - (float)j / fadeDenom) + nextSection[j] * ((float)j / fadeDenom)) / 2);

            var resampled = WhittakerShannon.Resample(section, count);
            result.SetSubVector(start, count, resampled);
            for (var j = start; j < start + count; j++)
            {
                coverage[j] = true;
                validity[j] = pitchSyncValidity[i];
            }
        }

        return (result, coverage, validity);
    }

    // Estimates the glottal-cycle modulation of the unvoiced part: for every valid pitch
    // period, the residual (wave - voiced) is split into nEnvelope chunks and the RMS per
    // chunk gives a low-resolution amplitude envelope over one period. Envelopes of the
    // periods overlapping a batch are averaged, and each row is normalised to unit mean
    // square so the modulation reshapes the noise within a period without changing its power.
    private static Matrix<float> MakeNoiseEnvelope(Vector<float> wave, Vector<float> voicedWave, bool[] coverage,
        PitchDetection pitchDetection, int stepSize, int batches, int nEnvelope)
    {
        var markers = pitchDetection.PitchMarkers(null);
        var markerValidity = pitchDetection.Validity(null);
        var output = Matrix<float>.Build.Dense(batches, nEnvelope, 1f);
        if (nEnvelope == 0) return output;
        var start = 0;
        var end = 0;
        for (var i = 0; i < batches; i++)
        {
            while (start + 1 < markers.Count && markers[start + 1] < i * stepSize) start++;
            while (end < markers.Count - 1 && markers[end] <= (i + 1) * stepSize) end++;
            var count = end - start;
            if (count == 0) continue; // no pitch periods in this batch: leave flat
            var buffer = Vector<float>.Build.Dense(nEnvelope, 0f);
            var used = 0;
            for (var j = start; j < end; j++)
            {
                if (!markerValidity[j]) continue;
                var pStart = markers[j];
                var pCount = markers[j + 1] - markers[j];
                for (var e = 0; e < nEnvelope; e++)
                {
                    var c0 = pStart + e * pCount / nEnvelope;
                    var c1 = pStart + (e + 1) * pCount / nEnvelope;
                    double sum = 0;
                    var usedSamples = 0;
                    for (var s = c0; s < c1; s++)
                    {
                        if (!coverage[s]) continue;
                        var r = wave[s] - voicedWave[s];
                        sum += r * r;
                        usedSamples++;
                    }
                    buffer[e] += usedSamples > 0 ? (float)Math.Sqrt(sum / usedSamples) : 0f;
                }
                used++;
            }
            if (used == 0) continue; // no valid periods in this batch: leave flat
            buffer /= used;
            var meanSquare = buffer.PointwisePower(2).Mean();
            if (meanSquare > 1e-12f)
                buffer /= (float)Math.Sqrt(meanSquare);
            else
                buffer = Vector<float>.Build.Dense(nEnvelope, 1f);
            output.SetRow(i, buffer);
        }
        return output;
    }

    public static (Matrix<float>, Matrix<float>) MakeUnvoicedPart(Matrix<Complex32> fourierCoeffs, Vector<float> wave,
        PitchDetection pitchDetection, int stepSize, int n, int nEnvelope)
    {
        var nBatches = wave.Count / stepSize;
        var pitchSyncWave = PitchSyncWaveFromCoeffs(fourierCoeffs);
        var (voicedWave, coverage, validity) = WaveFromPitchSyncWave(pitchSyncWave, pitchDetection, wave.Count);
        var output = Matrix<float>.Build.Dense(nBatches, n, 0);
        var sectionValidity = new bool[nBatches];
        var windowLength = 2 * n - 2;
        // Hann window of the same shape used during reconstruction, normalised to unit mean square
        // so the stored magnitudes directly correspond to the residual power spectrum
        var analysisWindow = Vector<float>.Build.Dense(windowLength,
            j => (float)Math.Pow(Math.Cos(Math.PI * (j - windowLength / 2.0) / windowLength), 2));
        analysisWindow = analysisWindow / (float)Math.Sqrt(analysisWindow.PointwisePower(2).Mean());
        for (var i = 0; i < nBatches; i++)
        {
            var windowStart = i * stepSize + (stepSize / 2 - n + 1);
            if (windowStart < 0) windowStart = 0;
            if (windowStart + windowLength > wave.Count) windowStart = wave.Count - windowLength;
            var window = wave.SubVector(windowStart, windowLength).ToArray();
            var voicedWindow = voicedWave.SubVector(windowStart, windowLength);
            var unvoicedWindow = new float[windowLength + 2]; // +2 to have enough storage for the (inplace) result
            for (var j = 0; j < windowLength; j++) unvoicedWindow[j] = analysisWindow[j] * (coverage[windowStart + j] ? (window[j] - voicedWindow[j]) : 0);
            Fourier.ForwardReal(unvoicedWindow, windowLength);
            for (var j = 0; j < n; j++)
                output[i, j] = (float)Math.Sqrt(Math.Pow(unvoicedWindow[2 * j], 2) + Math.Pow(unvoicedWindow[2 * j + 1], 2));
            sectionValidity[i] = validity[windowStart..(windowStart + windowLength)].All(val => val);
        }

        sectionValidity[0] = true;
        sectionValidity[^1] = true;
        for (var i = 0; i < nBatches; i++)
        {
            if (sectionValidity[i]) continue;
            var leftRowOffset = 0;
            while (!sectionValidity[i - leftRowOffset]) leftRowOffset--;
            var rightRowOffset = 0;
            while (!sectionValidity[i + rightRowOffset]) rightRowOffset++;
            output.SetRow(i, (output.Row(i - leftRowOffset) + output.Row(i + rightRowOffset)) / 2);
        }

        var filter = new KalmanFilter(0.1, 0.1);
        for (var i = 0; i < output.ColumnCount; i++)
        {
            var basis = output.Column(i).ToDouble();
            var filtered = filter.Filter(
                basis,
                basis[0],
                basis.Variance() + 0.0001,
                basis.Variance() * 0.5 + 0.0001);
            for (var j = 0; j < output.RowCount; j++)
                output[j, i] = filtered.Mean[j];
        }

        var noiseEnvelope = MakeNoiseEnvelope(wave, voicedWave, coverage, pitchDetection, stepSize, nBatches, nEnvelope);
        return (output, noiseEnvelope);
    }
}

internal static class VoicedAnalysis
{
    public static (Matrix<float>, Matrix<float>) MakeVoicedPart(
        Matrix<Complex32> fourierCoeffs,
        PitchDetection pitchDetection,
        int stepSize,
        int batches)
    {
        var markers = pitchDetection.PitchMarkers(null);
        var validity = pitchDetection.Validity(null);
        var start = 0;
        var end = 0;
        var outputAmps = Matrix<float>.Build.Dense(batches, fourierCoeffs.ColumnCount, 0);
        var outputPhases = Matrix<float>.Build.Dense(batches, fourierCoeffs.ColumnCount, 0);
        for (var i = 0; i < batches; i++)
        {
            while (start + 1 < markers.Count && markers[start + 1] < i * stepSize) start++;
            while (end < markers.Count - 1 && markers[end] <= (i + 1) * stepSize) end++;
            var count = end - start;
            var buffer = Vector<Complex32>.Build.Dense(fourierCoeffs.ColumnCount, 0);
            if (count == 0)
            {
                continue;
            }
            for (var j = start; j < end; j++)
                if (validity[j])
                    buffer += fourierCoeffs.Row(j);
                else
                    buffer += (fourierCoeffs.Row(j-1) + fourierCoeffs.Row(j + 1)) / 2;
            buffer /= count;

            var amps = Vector<float>.Build.Dense(fourierCoeffs.ColumnCount,
                j => buffer[j].Magnitude);
            var phases = Vector<float>.Build.Dense(fourierCoeffs.ColumnCount,
                j => buffer[j].Phase);
            var principalPhase = phases[1];
            phases.MapIndexedInplace((j, val) => (val - j * principalPhase) % (float)(2 * Math.PI));
            phases.MapInplace(val => val > Math.PI ? val - (float)(2 * Math.PI) : val);
            phases.MapInplace(val => val < -Math.PI ? val + (float)(2 * Math.PI) : val);
            outputAmps.SetRow(i, amps);
            outputPhases.SetRow(i, phases);

        }
        return (outputAmps, outputPhases);
    }
}
