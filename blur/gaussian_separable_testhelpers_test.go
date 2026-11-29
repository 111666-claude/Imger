package blur

import (
	"image"
	"image/color"
	"math"
	"math/rand"

	"github.com/ernyoke/imger/convolution"
	"github.com/ernyoke/imger/padding"
)

// -------------------------------------------------------------------------------------------------------
// Legacy 2D Gaussian blur, kept verbatim from the pre-optimization implementation so the new separable
// implementation can be compared against the exact output of the old algorithm. Test-only code.
// -------------------------------------------------------------------------------------------------------

func legacyGaussianBlurGray(img *image.Gray, radius float64, sigma float64, border padding.Border) (*image.Gray, error) {
	length := int(math.Ceil(2*radius + 1))
	kernel, _ := convolution.NewKernel(length, length)
	for x := 0; x < length; x++ {
		for y := 0; y < length; y++ {
			kernel.Set(x, y, legacyGaussianFunc(float64(x)-radius, float64(y)-radius, sigma))
		}
	}
	anchor := image.Point{X: int(math.Ceil(radius)), Y: int(math.Ceil(radius))}
	return convolution.ConvolveGray(img, kernel.Normalize(), anchor, border)
}

func legacyGaussianBlurRGBA(img *image.RGBA, radius float64, sigma float64, border padding.Border) (*image.RGBA, error) {
	length := int(math.Ceil(2*radius + 1))
	kernel, _ := convolution.NewKernel(length, length)
	for x := 0; x < length; x++ {
		for y := 0; y < length; y++ {
			kernel.Set(x, y, legacyGaussianFunc(float64(x)-radius, float64(y)-radius, sigma))
		}
	}
	anchor := image.Point{X: int(math.Ceil(radius)), Y: int(math.Ceil(radius))}
	return convolution.ConvolveRGBA(img, kernel.Normalize(), anchor, border)
}

func legacyGaussianFunc(x, y, sigma float64) float64 {
	sigSqr := sigma * sigma
	return (1.0 / (2 * math.Pi * sigSqr)) * math.Exp(-(x*x+y*y)/(2*sigSqr))
}

// -------------------------------------------------------------------------------------------------------
// Test helpers
// -------------------------------------------------------------------------------------------------------

func randomGrayImage(width, height int, seed int64) *image.Gray {
	img := image.NewGray(image.Rect(0, 0, width, height))
	rng := rand.New(rand.NewSource(seed))
	rng.Read(img.Pix)
	return img
}

func randomRGBAImage(width, height int, seed int64) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	rng := rand.New(rand.NewSource(seed))
	rng.Read(img.Pix)
	return img
}

// impulseGrayImage creates a gray image whose single non-zero pixel sits inside a non-zero bounds rectangle.
func impulseGrayImage(rect image.Rectangle) *image.Gray {
	img := image.NewGray(rect)
	center := image.Point{X: (rect.Min.X + rect.Max.X) / 2, Y: (rect.Min.Y + rect.Max.Y) / 2}
	img.SetGray(center.X, center.Y, color.Gray{Y: 255})
	return img
}

// impulseRGBAImage creates an RGBA image whose single non-zero pixel (opaque white) sits inside a non-zero
// bounds rectangle.
func impulseRGBAImage(rect image.Rectangle) *image.RGBA {
	img := image.NewRGBA(rect)
	center := image.Point{X: (rect.Min.X + rect.Max.X) / 2, Y: (rect.Min.Y + rect.Max.Y) / 2}
	img.Set(center.X, center.Y, color.RGBA{R: 255, G: 255, B: 255, A: 255})
	return img
}

func maxGrayDelta(a, b *image.Gray) (maxDelta int, at image.Point) {
	rect := a.Bounds()
	for y := rect.Min.Y; y < rect.Max.Y; y++ {
		for x := rect.Min.X; x < rect.Max.X; x++ {
			va := a.GrayAt(x, y).Y
			vb := b.GrayAt(x, y).Y
			delta := int(va) - int(vb)
			if delta < 0 {
				delta = -delta
			}
			if delta > maxDelta {
				maxDelta = delta
				at = image.Point{X: x, Y: y}
			}
		}
	}
	return maxDelta, at
}

func maxRGBADelta(a, b *image.RGBA) (maxDelta int, at image.Point) {
	rect := a.Bounds()
	for y := rect.Min.Y; y < rect.Max.Y; y++ {
		for x := rect.Min.X; x < rect.Max.X; x++ {
			ca := a.RGBAAt(x, y)
			cb := b.RGBAAt(x, y)
			for _, pair := range [4][2]uint8{
				{ca.R, cb.R}, {ca.G, cb.G}, {ca.B, cb.B}, {ca.A, cb.A},
			} {
				delta := int(pair[0]) - int(pair[1])
				if delta < 0 {
					delta = -delta
				}
				if delta > maxDelta {
					maxDelta = delta
					at = image.Point{X: x, Y: y}
				}
			}
		}
	}
	return maxDelta, at
}

// maxGraySymmetryDelta measures how asymmetric the impulse response is around the impulse center: the result of a
// symmetric filter must be invariant under a 180 degree rotation about the center.
func maxGraySymmetryDelta(img *image.Gray, center image.Point) int {
	maxDelta := 0
	rect := img.Bounds()
	for y := rect.Min.Y; y < rect.Max.Y; y++ {
		for x := rect.Min.X; x < rect.Max.X; x++ {
			mirrored := img.GrayAt(2*center.X-x, 2*center.Y-y).Y
			delta := int(img.GrayAt(x, y).Y) - int(mirrored)
			if delta < 0 {
				delta = -delta
			}
			if delta > maxDelta {
				maxDelta = delta
			}
		}
	}
	return maxDelta
}
