using MathNet.Numerics.IntegralTransforms;
using MathNet.Numerics.LinearAlgebra;

namespace libESPER_V2.Utils;

internal static class WhittakerShannon
{
    // Ideal low-pass filter: removes all FFT bins above maxBin so that resampling
    // to a grid with Nyquist maxBin does not alias. No-op when the signal is
    // already bandlimited to maxBin.
    private static Vector<float> LowPass(Vector<float> signal, int maxBin)
    {
        var count = signal.Count;
        var buffer = new float[count + 2];
        for (var i = 0; i < count; i++) buffer[i] = signal[i];
        Fourier.ForwardReal(buffer, count, FourierOptions.NoScaling);
        for (var k = maxBin + 1; 2 * k < buffer.Length; k++)
        {
            buffer[2 * k] = 0;
            if (2 * k + 1 < buffer.Length) buffer[2 * k + 1] = 0;
        }
        Fourier.InverseReal(buffer, count, FourierOptions.NoScaling);
        // NoScaling inverse returns count * x
        return Vector<float>.Build.Dense(count, i => buffer[i] / count);
    }

    public static Vector<float> Interpolate(Vector<float> wave, Vector<float> coords)
    {
        var alternatingWave = wave.MapIndexed((i, val) => i % 2 == 0 ? val : -val);
        var result = Vector<float>.Build.Dense(coords.Count, 0);
        for (var i = 0; i < coords.Count; i++)
        {
            var coord = coords[i];
            var nearest = (int)MathF.Round(coord);
            var multiplier = float.Sin((coord % 2.0f + 2.0f) % 2.0f * MathF.PI) / MathF.PI;
            var sum = 0.0f;
            if (nearest < wave.Count && nearest >= 0 && Math.Abs(coord - nearest) < 0.0001f)
            {
                for (var j = 0; j < nearest; j++)
                    sum += alternatingWave[j] / (coord - j);
                for (var j = nearest + 1; j < wave.Count; j++)
                    sum += alternatingWave[j] / (coord - j);
                sum *= multiplier;
                sum += wave[nearest];
            }
            else
            {
                for (var j = 0; j < wave.Count; j++)
                    sum += alternatingWave[j] / (coord - j);
                sum *= multiplier;
            }
            result[i] = sum;
        }

        return result;
    }
    public static Vector<float> Resample(Vector<float> signal, int n)
    {
        // Downsampling aliases content above the new Nyquist (bin n/2); low-pass first
        var source = signal.Count > n ? LowPass(signal, n / 2) : signal;
        var scale = Vector<float>.Build.Dense(n, i => i * (float)source.Count / n);
        return Interpolate(source, scale);
    }
}