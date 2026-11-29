package blur

import (
	"image"
	"image/color"
	"math"
	"testing"

	"github.com/ernyoke/imger/padding"
	"github.com/ernyoke/imger/utils"
)

// The optimization is allowed to differ from the legacy 2D output only by floating point rounding: every final
// pixel is stored as uint8, so an absolute difference of at most 1 per channel is the tightest meaningful bound.
const maxAllowedDelta = 1

var gaussianTestCases = []struct {
	name   string
	radius float64
	sigma  float64
	border padding.Border
}{
	{"r1_s2_constant", 1, 2, padding.BorderConstant},
	{"r3_s2_constant", 3, 2, padding.BorderConstant},
	{"r5_s5_replicate", 5, 5, padding.BorderReplicate},
	{"r5_s5_reflect", 5, 5, padding.BorderReflect},
	{"r7_s3_reflect", 7, 3, padding.BorderReflect},
	{"r10_s4_constant", 10, 4, padding.BorderConstant},
	// Non-integer radius: the legacy kernel side length is ceil(2*radius+1), which must stay identical.
	{"r2p5_s1p5_replicate", 2.5, 1.5, padding.BorderReplicate},
}

// TestGaussianBlurGrayMatchesLegacy2D compares the separable gray implementation pixel by pixel against the exact
// legacy 2D convolution for several radii, sigmas and border modes.
func TestGaussianBlurGrayMatchesLegacy2D(t *testing.T) {
	img := randomGrayImage(37, 29, 4242)
	for _, tc := range gaussianTestCases {
		t.Run(tc.name, func(t *testing.T) {
			expected, err := legacyGaussianBlurGray(img, tc.radius, tc.sigma, tc.border)
			if err != nil {
				t.Fatalf("legacy implementation failed: %v", err)
			}
			actual, err := GaussianBlurGray(img, tc.radius, tc.sigma, tc.border)
			if err != nil {
				t.Fatalf("separable implementation failed: %v", err)
			}
			delta, at := maxGrayDelta(expected, actual)
			if delta > maxAllowedDelta {
				t.Fatalf("max delta %d exceeds %d at %v", delta, maxAllowedDelta, at)
			}
			t.Logf("%s: max absolute gray delta vs legacy = %d", tc.name, delta)
		})
	}
}

// TestGaussianBlurRGBAMatchesLegacy2D does the same comparison for RGBA images, including the untouched alpha.
func TestGaussianBlurRGBAMatchesLegacy2D(t *testing.T) {
	img := randomRGBAImage(37, 29, 9001)
	for _, tc := range gaussianTestCases {
		t.Run(tc.name, func(t *testing.T) {
			expected, err := legacyGaussianBlurRGBA(img, tc.radius, tc.sigma, tc.border)
			if err != nil {
				t.Fatalf("legacy implementation failed: %v", err)
			}
			actual, err := GaussianBlurRGBA(img, tc.radius, tc.sigma, tc.border)
			if err != nil {
				t.Fatalf("separable implementation failed: %v", err)
			}
			delta, at := maxRGBADelta(expected, actual)
			if delta > maxAllowedDelta {
				t.Fatalf("max delta %d exceeds %d at %v", delta, maxAllowedDelta, at)
			}
			t.Logf("%s: max absolute RGBA delta vs legacy = %d", tc.name, delta)
		})
	}
}

// TestGaussianBlurGrayImpulseOnNonZeroBounds uses a small impulse image with a non-zero bounds rectangle, as
// requested: output bounds must be preserved and every output pixel must actually be written. The result is
// compared against the same blur run on a zero-origin copy of the image.
// (The legacy 2D code cannot be used as reference here because it writes through image.Image.Set, which silently
// drops pixels outside the backing slice when Bounds().Min is non-zero.)
func TestGaussianBlurGrayImpulseOnNonZeroBounds(t *testing.T) {
	rect := image.Rect(7, 11, 7+15, 11+11)
	img := impulseGrayImage(rect)

	for _, tc := range gaussianTestCases {
		t.Run(tc.name, func(t *testing.T) {
			actual, err := GaussianBlurGray(img, tc.radius, tc.sigma, tc.border)
			if err != nil {
				t.Fatalf("separable implementation failed: %v", err)
			}
			if !actual.Bounds().Eq(rect) {
				t.Fatalf("bounds changed: expected %v, got %v", rect, actual.Bounds())
			}
			center := image.Point{X: (rect.Min.X + rect.Max.X) / 2, Y: (rect.Min.Y + rect.Max.Y) / 2}
			if actual.GrayAt(center.X, center.Y).Y == 0 {
				t.Fatal("impulse center was not written (likely a non-zero bounds indexing bug)")
			}
			// Same result as on the zero-bounds version of the same image: non-zero bounds must only shift indices.
			shifted := image.NewGray(image.Rect(0, 0, rect.Dx(), rect.Dy()))
			for y := 0; y < rect.Dy(); y++ {
				for x := 0; x < rect.Dx(); x++ {
					shifted.SetGray(x, y, img.GrayAt(x+rect.Min.X, y+rect.Min.Y))
				}
			}
			reference, err := GaussianBlurGray(shifted, tc.radius, tc.sigma, tc.border)
			if err != nil {
				t.Fatalf("reference blur failed: %v", err)
			}
			delta, at := maxGrayDelta(shiftedBounds(rect, reference), actual)
			if delta != 0 {
				t.Fatalf("non-zero bounds changed the result, max delta %d at %v", delta, at)
			}
		})
	}
}

// shiftedBounds reinterprets a zero-origin image's pixels under the given bounds, purely for pixel comparison.
func shiftedBounds(rect image.Rectangle, src *image.Gray) *image.Gray {
	out := image.NewGray(rect)
	for y := 0; y < rect.Dy(); y++ {
		for x := 0; x < rect.Dx(); x++ {
			out.SetGray(x+rect.Min.X, y+rect.Min.Y, src.GrayAt(x, y))
		}
	}
	return out
}

// shiftedBoundsRGBA is the RGBA counterpart of shiftedBounds.
func shiftedBoundsRGBA(rect image.Rectangle, src *image.RGBA) *image.RGBA {
	out := image.NewRGBA(rect)
	for y := 0; y < rect.Dy(); y++ {
		for x := 0; x < rect.Dx(); x++ {
			out.Set(x+rect.Min.X, y+rect.Min.Y, src.RGBAAt(x, y))
		}
	}
	return out
}

// TestGaussianBlurGrayImpulseResponseSymmetric verifies the mathematical symmetry property directly: an impulse
// placed with the whole kernel window inside the image must produce a 180-degree-symmetric response under border
// modes whose extension is itself symmetric (constant zero padding and reflect).
func TestGaussianBlurGrayImpulseResponseSymmetric(t *testing.T) {
	const radius = 5
	anchor := int(radius)
	rect := image.Rect(0, 0, 4*anchor+1, 4*anchor+1)
	center := image.Point{X: rect.Dx() / 2, Y: rect.Dy() / 2}
	img := image.NewGray(rect)
	img.SetGray(center.X, center.Y, color.Gray{Y: 255})

	for _, border := range []padding.Border{padding.BorderConstant, padding.BorderReflect} {
		t.Run(borderName(border), func(t *testing.T) {
			result, err := GaussianBlurGray(img, radius, 3.5, border)
			if err != nil {
				t.Fatal(err)
			}
			if delta := maxGraySymmetryDelta(result, center); delta != 0 {
				t.Fatalf("impulse response not symmetric under %s, max delta %d", borderName(border), delta)
			}
		})
	}
}

// TestGaussianBlurRGBAImpulseOnNonZeroBounds is the RGBA counterpart on a non-zero bounds rectangle, checking that
// pixels are actually written and that alpha is preserved pixel by pixel.
func TestGaussianBlurRGBAImpulseOnNonZeroBounds(t *testing.T) {
	rect := image.Rect(7, 11, 7+15, 11+11)
	img := impulseRGBAImage(rect)

	for _, tc := range gaussianTestCases {
		t.Run(tc.name, func(t *testing.T) {
			actual, err := GaussianBlurRGBA(img, tc.radius, tc.sigma, tc.border)
			if err != nil {
				t.Fatalf("separable implementation failed: %v", err)
			}
			if !actual.Bounds().Eq(rect) {
				t.Fatalf("bounds changed: expected %v, got %v", rect, actual.Bounds())
			}
			center := image.Point{X: (rect.Min.X + rect.Max.X) / 2, Y: (rect.Min.Y + rect.Max.Y) / 2}
			centerPixel := actual.RGBAAt(center.X, center.Y)
			if centerPixel.R == 0 || centerPixel.G == 0 || centerPixel.B == 0 || centerPixel.A == 0 {
				t.Fatalf("impulse center was not written (likely a non-zero bounds indexing bug): %v", centerPixel)
			}
			// Alpha must be copied through pixel by pixel, including pixels whose alpha is zero.
			for y := rect.Min.Y; y < rect.Max.Y; y++ {
				for x := rect.Min.X; x < rect.Max.X; x++ {
					if actual.RGBAAt(x, y).A != img.RGBAAt(x, y).A {
						t.Fatalf("alpha changed at %v: got %d, want %d",
							image.Point{X: x, Y: y}, actual.RGBAAt(x, y).A, img.RGBAAt(x, y).A)
					}
				}
			}
			// Color channels and alpha must match the zero-bounds version of the same image.
			shifted := image.NewRGBA(image.Rect(0, 0, rect.Dx(), rect.Dy()))
			for y := 0; y < rect.Dy(); y++ {
				for x := 0; x < rect.Dx(); x++ {
					shifted.Set(x, y, img.RGBAAt(x+rect.Min.X, y+rect.Min.Y))
				}
			}
			reference, err := GaussianBlurRGBA(shifted, tc.radius, tc.sigma, tc.border)
			if err != nil {
				t.Fatalf("reference blur failed: %v", err)
			}
			if delta, at := maxRGBADelta(shiftedBoundsRGBA(rect, reference), actual); delta != 0 {
				t.Fatalf("non-zero bounds changed the result, max delta %d at %v", delta, at)
			}
		})
	}
}

// TestGaussianBlurGrayConstantImage checks that a constant image stays constant under every supported border mode.
// Under replicate/reflect padding every sampled neighbor has the same value and the kernel weights sum to exactly
// 1, so every output pixel equals the input. Under constant (zero) padding the interior, whose full kernel window
// lies inside the image, must stay unchanged.
func TestGaussianBlurGrayConstantImage(t *testing.T) {
	const value = 137
	rect := image.Rect(0, 0, 21, 17)
	img := image.NewGray(rect)
	for i := range img.Pix {
		img.Pix[i] = value
	}
	for _, border := range []padding.Border{padding.BorderReplicate, padding.BorderReflect, padding.BorderConstant} {
		t.Run(borderName(border), func(t *testing.T) {
			result, err := GaussianBlurGray(img, 6, 3, border)
			if err != nil {
				t.Fatalf("blur failed: %v", err)
			}
			inset := 6
			for y := rect.Min.Y + inset; y < rect.Max.Y-inset; y++ {
				for x := rect.Min.X + inset; x < rect.Max.X-inset; x++ {
					if got := result.GrayAt(x, y).Y; got != value {
						t.Fatalf("constant image changed at %v: got %d, want %d", image.Point{X: x, Y: y}, got, value)
					}
				}
			}
			if border == padding.BorderConstant {
				return
			}
			for y := rect.Min.Y; y < rect.Max.Y; y++ {
				for x := rect.Min.X; x < rect.Max.X; x++ {
					if got := result.GrayAt(x, y).Y; got != value {
						t.Fatalf("constant image changed at %v: got %d, want %d", image.Point{X: x, Y: y}, got, value)
					}
				}
			}
		})
	}
}

// TestGaussianBlurRGBAConstantImage checks the same constant-input property per channel for RGBA images.
func TestGaussianBlurRGBAConstantImage(t *testing.T) {
	rect := image.Rect(0, 0, 21, 17)
	img := image.NewRGBA(rect)
	base := color.RGBA{R: 40, G: 120, B: 200, A: 230}
	for y := rect.Min.Y; y < rect.Max.Y; y++ {
		for x := rect.Min.X; x < rect.Max.X; x++ {
			img.Set(x, y, base)
		}
	}
	for _, border := range []padding.Border{padding.BorderReplicate, padding.BorderReflect, padding.BorderConstant} {
		t.Run(borderName(border), func(t *testing.T) {
			result, err := GaussianBlurRGBA(img, 6, 3, border)
			if err != nil {
				t.Fatalf("blur failed: %v", err)
			}
			inset := 6
			for y := rect.Min.Y + inset; y < rect.Max.Y-inset; y++ {
				for x := rect.Min.X + inset; x < rect.Max.X-inset; x++ {
					if got := result.RGBAAt(x, y); got != base {
						t.Fatalf("interior pixel changed at %v: got %v, want %v", image.Point{X: x, Y: y}, got, base)
					}
				}
			}
			if border == padding.BorderConstant {
				return
			}
			for y := rect.Min.Y; y < rect.Max.Y; y++ {
				for x := rect.Min.X; x < rect.Max.X; x++ {
					if got := result.RGBAAt(x, y); got != base {
						t.Fatalf("constant image changed at %v: got %v, want %v", image.Point{X: x, Y: y}, got, base)
					}
				}
			}
		})
	}
}

// TestGaussianBlurInvalidParameters makes sure illegal parameters keep producing explicit errors.
func TestGaussianBlurInvalidParameters(t *testing.T) {
	gray := image.NewGray(image.Rect(0, 0, 4, 4))
	rgba := image.NewRGBA(image.Rect(0, 0, 4, 4))
	cases := []struct {
		name   string
		radius float64
		sigma  float64
	}{
		{"zero radius", 0, 2},
		{"negative radius", -1, 2},
		{"NaN radius", math.NaN(), 2},
		{"infinite radius", math.Inf(1), 2},
		{"zero sigma", 2, 0},
		{"negative sigma", 2, -3},
		{"NaN sigma", 2, math.NaN()},
		{"infinite sigma", 2, math.Inf(1)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := GaussianBlurGray(gray, tc.radius, tc.sigma, padding.BorderReflect); err == nil {
				t.Fatal("GaussianBlurGray: expected error, got nil")
			}
			if _, err := GaussianBlurRGBA(rgba, tc.radius, tc.sigma, padding.BorderReflect); err == nil {
				t.Fatal("GaussianBlurRGBA: expected error, got nil")
			}
		})
	}
}

// TestGaussianBlurUnknownBorder keeps the padding package's explicit error for unsupported border modes.
func TestGaussianBlurUnknownBorder(t *testing.T) {
	gray := image.NewGray(image.Rect(0, 0, 4, 4))
	rgba := image.NewRGBA(image.Rect(0, 0, 4, 4))
	if _, err := GaussianBlurGray(gray, 2, 2, padding.Border(42)); err == nil {
		t.Fatal("GaussianBlurGray: expected error for unknown border, got nil")
	}
	if _, err := GaussianBlurRGBA(rgba, 2, 2, padding.Border(42)); err == nil {
		t.Fatal("GaussianBlurRGBA: expected error for unknown border, got nil")
	}
}

// TestGaussianBlurKernelWeightSum documents the normalization invariant the constant-image property relies on.
func TestGaussianBlurKernelWeightSum(t *testing.T) {
	for _, radius := range []float64{1, 2.5, 5, 10} {
		length := kernelSideLength(radius)
		kernel := generateGaussianKernel1D(length, radius, 4.0)
		sum := 0.0
		for _, w := range kernel {
			sum += w
		}
		if math.Abs(sum-1.0) > 1e-12 {
			t.Fatalf("radius %v: 1D kernel weights sum to %.15f, want 1", radius, sum)
		}
	}
}

// TestGaussianBlurBoundsPreservedOnGirlImage verifies the acceptance-test image path keeps the same bounds.
func TestGaussianBlurBoundsPreservedOnGirlImage(t *testing.T) {
	gray := randomGrayImage(40, 30, 7)
	rgba := randomRGBAImage(40, 30, 11)
	blurredGray, err := GaussianBlurGray(gray, 7, 6, padding.BorderReflect)
	if err != nil {
		t.Fatal(err)
	}
	blurredRGBA, err := GaussianBlurRGBA(rgba, 5, 500, padding.BorderReflect)
	if err != nil {
		t.Fatal(err)
	}
	if !blurredGray.Bounds().Eq(gray.Bounds()) || !blurredRGBA.Bounds().Eq(rgba.Bounds()) {
		t.Fatal("output bounds differ from input bounds")
	}
	// The very large sigma relative to the kernel produces nearly uniform weights: compare against the legacy path.
	legacyRGBA, err := legacyGaussianBlurRGBA(rgba, 5, 500, padding.BorderReflect)
	if err != nil {
		t.Fatal(err)
	}
	if delta, at := maxRGBADelta(legacyRGBA, blurredRGBA); delta > maxAllowedDelta {
		t.Fatalf("large sigma case: max delta %d exceeds %d at %v", delta, maxAllowedDelta, at)
	}
}

func borderName(border padding.Border) string {
	switch border {
	case padding.BorderConstant:
		return "constant"
	case padding.BorderReplicate:
		return "replicate"
	case padding.BorderReflect:
		return "reflect"
	default:
		return "unknown"
	}
}

// Sanity check that the existing offset-based comparison utility still accepts the new gray output.
func TestGaussianBlurGrayExistingStyleComparison(t *testing.T) {
	input := image.Gray{
		Rect:   image.Rect(0, 0, 3, 3),
		Stride: 3,
		Pix: []uint8{
			0xFF, 0x80, 0x56,
			0x56, 0x80, 0x69,
			0xEE, 0x29, 0xBB,
		},
	}
	expected := &image.Gray{
		Rect:   image.Rect(0, 0, 3, 3),
		Stride: 3,
		Pix: []uint8{
			0x47, 0x5A, 0x33,
			0x64, 0x88, 0x4D,
			0x3B, 0x59, 0x36,
		},
	}
	result, err := GaussianBlurGray(&input, 1, 2, padding.BorderConstant)
	if err != nil {
		t.Fatal(err)
	}
	utils.CompareGrayImagesWithOffset(t, expected, result, 1)
}
