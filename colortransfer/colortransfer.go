// Package colortransfer contains algorithms for transferring the color distribution of a reference image onto a
// source image. The transfer is performed in the CIELAB perceptual color space, therefore not only the luminance but
// also the chromatic information is aligned with the reference image.
package colortransfer

import (
	"errors"
	"image"
	"math"
)

// D65 reference white point (2 degree standard observer).
const (
	whitePointX = 95.047
	whitePointY = 100.0
	whitePointZ = 108.883
)

// Constants used by the sRGB transfer function and the CIELAB conversion.
const (
	sRGBThreshold = 0.04045
	sRGBScale     = 12.92
	sRGBGamma     = 2.4
	sRGBOffset    = 0.055

	labEpsilon = 216.0 / 24389.0
	labKappa   = 24389.0 / 27.0
)

// channelStats holds the mean and the (population) standard deviation of a single color channel, computed from the
// visible pixels of an image.
type channelStats struct {
	mean   float64
	stdDev float64
}

// TransferRGBA maps the color distribution of the source image onto the color distribution of the reference image and
// returns a new RGBA image. Both images remain unmodified.
//
// The statistics (per channel mean and standard deviation) are computed in the CIELAB color space, using only the
// visible pixels (pixels with an alpha value greater than 0), so transparent pixels do not dominate the result. Each
// source channel is mapped so that its mean and standard deviation match the reference distribution:
//
//	lab' = (lab - mean(source)) * stdDev(reference) / stdDev(source) + mean(reference)
//
// strength defines the amount of transfer applied: 0.0 leaves the source image unchanged, 1.0 performs a full
// transfer, values in between blend the original and the transferred pixels. Channels without any variance and
// constant images produce a stable output: only the mean shift is applied in such cases.
// The returned image preserves the dimensions (including non-zero bounds) and the alpha channel of the source image.
func TransferRGBA(source *image.RGBA, reference *image.RGBA, strength float64) (*image.RGBA, error) {
	if source == nil {
		return nil, errors.New("source image is nil")
	}
	if reference == nil {
		return nil, errors.New("reference image is nil")
	}
	if strength < 0.0 {
		return nil, errors.New("strength should be greater or equal to 0.0")
	}
	if math.IsNaN(strength) || math.IsInf(strength, 0) {
		return nil, errors.New("strength should be a finite number")
	}
	// Zero strength is an identity operation. Skip every conversion so the result is bit-for-bit identical.
	if strength == 0.0 {
		return copyRGBA(source), nil
	}

	sourceStats, sourceCount := labStats(source)
	referenceStats, referenceCount := labStats(reference)
	if sourceCount == 0 {
		// The source has no visible pixels: there is nothing to transfer, return an identical copy.
		return copyRGBA(source), nil
	}
	if referenceCount == 0 {
		return nil, errors.New("reference image contains no visible pixels")
	}

	// Per channel scaling factor. A zero variance source channel must not be scaled, otherwise the (constant)
	// pixels of that channel would be transformed into NaN values.
	var scale [3]float64
	for c := 0; c < 3; c++ {
		if sourceStats[c].stdDev > 0.0 {
			scale[c] = referenceStats[c].stdDev / sourceStats[c].stdDev
		} else {
			scale[c] = 1.0
		}
	}

	result := image.NewRGBA(source.Rect)
	bounds := source.Bounds()
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			pixel := source.RGBAAt(x, y)
			resultPixel := pixel
			if pixel.A != 0 {
				l, a, b := rgbToLab(pixel.R, pixel.G, pixel.B)
				lab := [3]float64{l, a, b}
				var transferred [3]float64
				for c := 0; c < 3; c++ {
					mapped := (lab[c]-sourceStats[c].mean)*scale[c] + referenceStats[c].mean
					// Blend the original pixel with the fully transferred pixel according to the strength.
					transferred[c] = lab[c] + strength*(mapped-lab[c])
				}
				r, g, bl := labToRGB(transferred[0], transferred[1], transferred[2])
				resultPixel.R = r
				resultPixel.G = g
				resultPixel.B = bl
			}
			result.SetRGBA(x, y, resultPixel)
		}
	}
	return result, nil
}

// labStats computes the per channel mean and population standard deviation in the CIELAB color space from the visible
// (alpha > 0) pixels of an RGBA image. It returns the statistics and the number of pixels taken into account.
func labStats(img *image.RGBA) ([3]channelStats, int) {
	var sum [3]float64
	count := 0
	bounds := img.Bounds()
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			pixel := img.RGBAAt(x, y)
			if pixel.A == 0 {
				continue
			}
			l, a, b := rgbToLab(pixel.R, pixel.G, pixel.B)
			sum[0] += l
			sum[1] += a
			sum[2] += b
			count++
		}
	}
	if count == 0 {
		return [3]channelStats{}, 0
	}

	var mean [3]float64
	for c := 0; c < 3; c++ {
		mean[c] = sum[c] / float64(count)
	}

	var squaredDiffSum [3]float64
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			pixel := img.RGBAAt(x, y)
			if pixel.A == 0 {
				continue
			}
			lab := [3]float64{}
			lab[0], lab[1], lab[2] = rgbToLab(pixel.R, pixel.G, pixel.B)
			for c := 0; c < 3; c++ {
				diff := lab[c] - mean[c]
				squaredDiffSum[c] += diff * diff
			}
		}
	}

	var stats [3]channelStats
	for c := 0; c < 3; c++ {
		stats[c] = channelStats{
			mean:   mean[c],
			stdDev: math.Sqrt(squaredDiffSum[c] / float64(count)),
		}
	}
	return stats, count
}

// copyRGBA returns a deep copy of the given RGBA image preserving its bounds and stride.
func copyRGBA(img *image.RGBA) *image.RGBA {
	copyImage := image.NewRGBA(img.Rect)
	copy(copyImage.Pix, img.Pix)
	return copyImage
}

// rgbToLab converts an 8 bit sRGB color into CIELAB (D65).
func rgbToLab(r, g, b uint8) (float64, float64, float64) {
	rl := srgbToLinear(float64(r) / 255.0)
	gl := srgbToLinear(float64(g) / 255.0)
	bl := srgbToLinear(float64(b) / 255.0)

	// Linear sRGB (D65) to CIE XYZ.
	x := (rl*0.4124564 + gl*0.3575761 + bl*0.1804375) * 100.0
	y := (rl*0.2126729 + gl*0.7151522 + bl*0.0721750) * 100.0
	z := (rl*0.0193339 + gl*0.1191920 + bl*0.9503041) * 100.0

	return xyzToLab(x, y, z)
}

// labToRGB converts a CIELAB (D65) color back into an 8 bit sRGB color, clamping out of gamut values.
func labToRGB(l, a, b float64) (uint8, uint8, uint8) {
	x, y, z := labToXYZ(l, a, b)
	x /= 100.0
	y /= 100.0
	z /= 100.0

	// CIE XYZ to linear sRGB (D65).
	rl := x*3.2404542 + y*-1.5371385 + z*-0.4985314
	gl := x*-0.9692660 + y*1.8760108 + z*0.0415560
	bl := x*0.0556434 + y*-0.2040259 + z*1.0572252

	r := linearToSRGB(rl)
	g := linearToSRGB(gl)
	blue := linearToSRGB(bl)
	return clampToUint8(r), clampToUint8(g), clampToUint8(blue)
}

// xyzToLab converts a CIE XYZ color (D65 reference white) into CIELAB.
func xyzToLab(x, y, z float64) (float64, float64, float64) {
	fx := labPivot(x / whitePointX)
	fy := labPivot(y / whitePointY)
	fz := labPivot(z / whitePointZ)

	l := 116.0*fy - 16.0
	a := 500.0 * (fx - fy)
	b := 200.0 * (fy - fz)
	return l, a, b
}

// labToXYZ converts a CIELAB color (D65 reference white) back into CIE XYZ.
func labToXYZ(l, a, b float64) (float64, float64, float64) {
	fy := (l + 16.0) / 116.0
	fx := fy + a/500.0
	fz := fy - b/200.0

	x := whitePointX * labPivotInverse(fx)
	y := whitePointY * labPivotInverse(fy)
	z := whitePointZ * labPivotInverse(fz)
	return x, y, z
}

// labPivot is the non-linear pivot function f used by the CIELAB conversion.
func labPivot(t float64) float64 {
	if t > labEpsilon {
		return math.Cbrt(t)
	}
	return (labKappa*t + 16.0) / 116.0
}

// labPivotInverse is the inverse of labPivot.
func labPivotInverse(f float64) float64 {
	fCube := f * f * f
	if fCube > labEpsilon {
		return fCube
	}
	return (116.0*f - 16.0) / labKappa
}

// srgbToLinear converts a normalized (0-1) sRGB channel value to linear RGB.
func srgbToLinear(value float64) float64 {
	if value <= sRGBThreshold {
		return value / sRGBScale
	}
	return math.Pow((value+sRGBOffset)/(1.0+sRGBOffset), sRGBGamma)
}

// linearToSRGB converts a linear RGB channel value to a normalized (0-1) sRGB value.
func linearToSRGB(value float64) float64 {
	if value <= 0.0 {
		return 0.0
	}
	if value <= sRGBThreshold/sRGBScale {
		return value * sRGBScale
	}
	return (1.0+sRGBOffset)*math.Pow(value, 1.0/sRGBGamma) - sRGBOffset
}

// clampToUint8 scales a normalized (0-1) channel value to 8 bit and clamps it to the valid range.
func clampToUint8(normalized float64) uint8 {
	value := math.Round(normalized * 255.0)
	if value < 0.0 {
		return 0
	}
	if value > 255.0 {
		return 255
	}
	return uint8(value)
}
