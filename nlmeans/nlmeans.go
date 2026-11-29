// Package nlmeans implements non-local means (NLM) denoising for grayscale and RGBA images.
//
// Unlike a box or Gaussian blur, which mixes pixels solely by spatial distance,
// non-local means compares the neighbourhood (patch) around every pixel with the
// patches around the candidate pixels in a search window. Only candidates whose
// patches look similar are averaged. Repeated texture patches are therefore
// reinforced and denoised, while patches on opposite sides of a high-contrast
// edge have a large distance and get a weight close to zero, which prevents
// blending across the edge.
package nlmeans

import (
	"errors"
	"image"
	"image/color"
	"math"

	"github.com/ernyoke/imger/utils"
)

// maxRadius is the largest accepted patch or search radius. It is far above any
// practical value and keeps the window sizes free from integer overflow.
const maxRadius = 1 << 15

// Params configures the non-local means filter.
type Params struct {
	// PatchRadius is the radius of the comparison patch. A radius r compares
	// (2*r+1)x(2*r+1) neighbourhoods. A value of 0 compares single pixels.
	PatchRadius int
	// SearchRadius is the radius of the search window. A radius r considers the
	// pixels in a (2*r+1)x(2*r+1) window around the current pixel.
	SearchRadius int
	// Strength is the filtering strength (h). The patch distance is a mean
	// squared difference per channel sample, so Strength is expressed in the
	// same units as the pixels. Larger values let less similar patches
	// contribute, smaller values restrict averaging to near-identical patches.
	// It must be a positive finite number.
	Strength float64
}

func (p Params) validate() error {
	switch {
	case p.PatchRadius < 0:
		return errors.New("nlmeans: patch radius must not be negative")
	case p.SearchRadius < 0:
		return errors.New("nlmeans: search radius must not be negative")
	case p.PatchRadius > maxRadius || p.SearchRadius > maxRadius:
		return errors.New("nlmeans: radius exceeds the supported maximum")
	case math.IsNaN(p.Strength) || math.IsInf(p.Strength, 0) || p.Strength <= 0:
		return errors.New("nlmeans: strength must be a positive finite number")
	}
	return nil
}

// DenoiseGray applies non-local means denoising to a grayscale image.
//
// For every pixel p the result is the weighted average of the pixels q in the
// search window:
//
//	result(p) = sum(w(p,q) * img(q)) / sum(w(p,q))
//	w(p,q)    = exp(-d(p,q) / Strength^2)
//
// where d(p,q) is the mean squared difference between the patch around p and
// the patch around q. The centre pixel is always part of the average.
//
// Candidates whose coordinates fall outside the image are ignored, i.e. the
// search window is truncated at the image bounds. Patch samples outside the
// image are clamped to the nearest border pixel. Both rules are deterministic.
//
// The input image is not modified. The result has the same bounds as the input.
func DenoiseGray(img *image.Gray, params Params) (*image.Gray, error) {
	if img == nil {
		return nil, errors.New("nlmeans: image must not be nil")
	}
	if err := params.validate(); err != nil {
		return nil, err
	}

	bounds := img.Bounds()
	result := image.NewGray(bounds)
	search := params.SearchRadius
	patch := params.PatchRadius
	strength := params.Strength

	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			center := image.Point{X: x, Y: y}
			loX, hiX := searchRange(x, search, bounds.Min.X, bounds.Max.X)
			loY, hiY := searchRange(y, search, bounds.Min.Y, bounds.Max.Y)
			weightedSum := 0.0
			weightSum := 0.0
			for ny := loY; ny <= hiY; ny++ {
				for nx := loX; nx <= hiX; nx++ {
					candidate := image.Point{X: nx, Y: ny}
					w := weight(grayPatchDistance(img, center, candidate, patch), strength)
					weightedSum += w * float64(img.GrayAt(nx, ny).Y)
					weightSum += w
				}
			}
			result.SetGray(x, y, color.Gray{Y: roundToUint8(weightedSum / weightSum)})
		}
	}
	return result, nil
}

// DenoiseRGBA applies non-local means denoising to an RGBA image.
//
// The red, green and blue channels are filtered together. Their combined mean
// squared patch difference is used to compute the weight, so every channel
// sample contributes equally. The alpha channel is not filtered: it is copied
// unchanged from the corresponding input pixel.
//
// Search window truncation and patch border handling are the same as in
// DenoiseGray. The input image is not modified and the result keeps the input
// bounds.
func DenoiseRGBA(img *image.RGBA, params Params) (*image.RGBA, error) {
	if img == nil {
		return nil, errors.New("nlmeans: image must not be nil")
	}
	if err := params.validate(); err != nil {
		return nil, err
	}

	bounds := img.Bounds()
	result := image.NewRGBA(bounds)
	search := params.SearchRadius
	patch := params.PatchRadius
	strength := params.Strength

	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			center := image.Point{X: x, Y: y}
			loX, hiX := searchRange(x, search, bounds.Min.X, bounds.Max.X)
			loY, hiY := searchRange(y, search, bounds.Min.Y, bounds.Max.Y)
			sumR, sumG, sumB := 0.0, 0.0, 0.0
			weightSum := 0.0
			for ny := loY; ny <= hiY; ny++ {
				for nx := loX; nx <= hiX; nx++ {
					candidate := image.Point{X: nx, Y: ny}
					w := weight(rgbaPatchDistance(img, center, candidate, patch), strength)
					pixel := img.RGBAAt(nx, ny)
					sumR += w * float64(pixel.R)
					sumG += w * float64(pixel.G)
					sumB += w * float64(pixel.B)
					weightSum += w
				}
			}
			alpha := img.RGBAAt(x, y).A
			result.SetRGBA(x, y, color.RGBA{
				R: roundToUint8(sumR / weightSum),
				G: roundToUint8(sumG / weightSum),
				B: roundToUint8(sumB / weightSum),
				A: alpha,
			})
		}
	}
	return result, nil
}

// searchRange clips the interval [center-radius, center+radius] to the pixels
// in [min, max). Candidates outside the image are therefore skipped, and the
// clipped interval is never empty for a centre inside the image.
func searchRange(center, radius, min, max int) (int, int) {
	lo := utils.ClampInt(center-radius, min, max-1)
	hi := utils.ClampInt(center+radius, min, max-1)
	return lo, hi
}

// grayPatchDistance returns the mean squared difference between the patches
// centred at a and b. Patch samples outside the image are clamped to the
// nearest border pixel, which makes the result well-defined for every pair of
// in-bounds centres.
func grayPatchDistance(img *image.Gray, a, b image.Point, radius int) float64 {
	bounds := img.Bounds()
	sum := 0.0
	count := 0
	for dy := -radius; dy <= radius; dy++ {
		ay := utils.ClampInt(a.Y+dy, bounds.Min.Y, bounds.Max.Y-1)
		by := utils.ClampInt(b.Y+dy, bounds.Min.Y, bounds.Max.Y-1)
		for dx := -radius; dx <= radius; dx++ {
			ax := utils.ClampInt(a.X+dx, bounds.Min.X, bounds.Max.X-1)
			bx := utils.ClampInt(b.X+dx, bounds.Min.X, bounds.Max.X-1)
			diff := float64(img.GrayAt(ax, ay).Y) - float64(img.GrayAt(bx, by).Y)
			sum += diff * diff
			count++
		}
	}
	return sum / float64(count)
}

// rgbaPatchDistance returns the mean squared difference over the red, green and
// blue channels of the patches centred at a and b. Alpha is deliberately
// excluded, because it is preserved rather than filtered.
func rgbaPatchDistance(img *image.RGBA, a, b image.Point, radius int) float64 {
	bounds := img.Bounds()
	sum := 0.0
	count := 0
	for dy := -radius; dy <= radius; dy++ {
		ay := utils.ClampInt(a.Y+dy, bounds.Min.Y, bounds.Max.Y-1)
		by := utils.ClampInt(b.Y+dy, bounds.Min.Y, bounds.Max.Y-1)
		for dx := -radius; dx <= radius; dx++ {
			ax := utils.ClampInt(a.X+dx, bounds.Min.X, bounds.Max.X-1)
			bx := utils.ClampInt(b.X+dx, bounds.Min.X, bounds.Max.X-1)
			pa := img.RGBAAt(ax, ay)
			pb := img.RGBAAt(bx, by)
			dr := float64(pa.R) - float64(pb.R)
			dg := float64(pa.G) - float64(pb.G)
			db := float64(pa.B) - float64(pb.B)
			sum += dr*dr + dg*dg + db*db
			count += 3
		}
	}
	return sum / float64(count)
}

// weight converts a mean squared patch distance into a non-local means weight.
// Identical patches always get weight 1, even for an extremely small Strength
// whose square would underflow to zero.
func weight(distance, strength float64) float64 {
	if distance <= 0 {
		return 1
	}
	squared := strength * strength
	if squared == 0 {
		return 0
	}
	return math.Exp(-distance / squared)
}

// roundToUint8 rounds to the nearest integer and clamps the value to the uint8
// range. Rounding keeps a constant or exactly repeated image unchanged.
func roundToUint8(value float64) uint8 {
	return uint8(utils.ClampF64(math.Round(value), float64(utils.MinUint8), float64(utils.MaxUint8)))
}
