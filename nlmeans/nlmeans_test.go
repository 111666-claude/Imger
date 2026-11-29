package nlmeans

import (
	"image"
	"image/color"
	"math"
	"testing"

	"github.com/ernyoke/imger/utils"
)

// ----------------------------------Fixed sample------------------------------------
//
// fixedSample is the fixed test image required by the specification. It contains
// two vertically adjacent, identical texture blocks and one block of a different
// brightness, separated by a sharp vertical boundary:
//
//	texture block A:  x in [0, 5)    checkerboard of 20 / 220
//	texture block A': x in [5, 10)   a literal copy of block A
//	bright    block B: x in [10, 15) constant 255
//
// Blocks A and A' are copies, so the patch centred at (2, y) and the patch
// centred at (7, y) are identical and must receive the maximum weight, even
// though the two blocks are separated in space. A patch centred in block B is
// very different from either texture patch and must receive an almost zero
// weight. The sample therefore lets the test check the weights and the output
// without relying on floating point coincidences.
const (
	fixedSize        = 15
	textureLow       = 20
	textureHigh      = 220
	fixedBlockWidth  = 5
	brightBlockStart = 10
	brightValue      = 255
)

// fixedTextureValue is the checkerboard value inside the texture blocks.
func fixedTextureValue(x, y int) uint8 {
	if (x+y)%2 == 0 {
		return textureHigh
	}
	return textureLow
}

func fixedSampleValue(x, y int) uint8 {
	switch {
	case x < fixedBlockWidth:
		return fixedTextureValue(x, y)
	case x < brightBlockStart:
		// Literal copy of the first block.
		return fixedTextureValue(x-fixedBlockWidth, y)
	default:
		return brightValue
	}
}

func buildFixedGraySample() *image.Gray {
	img := image.NewGray(image.Rect(0, 0, fixedSize, fixedSize))
	for y := 0; y < fixedSize; y++ {
		for x := 0; x < fixedSize; x++ {
			img.SetGray(x, y, color.Gray{Y: fixedSampleValue(x, y)})
		}
	}
	return img
}

func buildFixedRGBASample() *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, fixedSize, fixedSize))
	for y := 0; y < fixedSize; y++ {
		for x := 0; x < fixedSize; x++ {
			value := fixedSampleValue(x, y)
			// Alpha is position dependent so that a wrongly filtered or lost
			// alpha channel is detectable.
			alpha := uint8(255 - (x*3+y*7)%64)
			img.SetRGBA(x, y, color.RGBA{R: value, G: value, B: value, A: alpha})
		}
	}
	return img
}

// ----------------------------------Unit tests------------------------------------

func TestDenoiseGrayConstantImageIsIdentity(t *testing.T) {
	const value = uint8(77)
	img := image.NewGray(image.Rect(0, 0, 7, 5))
	for y := 0; y < 5; y++ {
		for x := 0; x < 7; x++ {
			img.SetGray(x, y, color.Gray{Y: value})
		}
	}
	params := Params{PatchRadius: 2, SearchRadius: 3, Strength: 10}
	result, err := DenoiseGray(img, params)
	if err != nil {
		t.Fatal(err)
	}
	utils.CompareGrayImages(t, img, result)
}

func TestDenoiseRGBAConstantImageIsIdentity(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 7, 5))
	for y := 0; y < 5; y++ {
		for x := 0; x < 7; x++ {
			img.SetRGBA(x, y, color.RGBA{R: 40, G: 120, B: 200, A: 255})
		}
	}
	result, err := DenoiseRGBA(img, Params{PatchRadius: 2, SearchRadius: 3, Strength: 10})
	if err != nil {
		t.Fatal(err)
	}
	utils.CompareRGBAImages(t, img, result)
}

// TestDenoiseWeightsOnFixedSample verifies the weight of the fixed sample:
// identical repeated patches get weight 1, patches across the brightness
// boundary get an almost zero weight, and the result is between the two.
func TestDenoiseWeightsOnFixedSample(t *testing.T) {
	img := buildFixedGraySample()
	const y = 7
	const strength = 10

	// The patch around (2,7) lies in block A, the patch around (7,7) lies in
	// block A' at the same relative position. They are copies of each other.
	repeatedDistance := grayPatchDistance(img, image.Point{X: 2, Y: y}, image.Point{X: 7, Y: y}, 1)
	if repeatedDistance != 0 {
		t.Fatalf("repeated texture patches should be identical, distance was %v", repeatedDistance)
	}
	repeatedWeight := weight(repeatedDistance, strength)
	if repeatedWeight != 1 {
		t.Fatalf("an identical patch should have weight 1, got %v", repeatedWeight)
	}

	// The patch around (12,7) lies deep inside the bright block and is very
	// different from the texture patch.
	brightDistance := grayPatchDistance(img, image.Point{X: 2, Y: y}, image.Point{X: 12, Y: y}, 1)
	if brightDistance <= repeatedDistance {
		t.Fatalf("patch across the boundary should be farther than a repeated patch: %v <= %v", brightDistance, repeatedDistance)
	}
	brightWeight := weight(brightDistance, strength)
	if brightWeight > 1e-6 {
		t.Fatalf("a patch across the brightness boundary should have an almost zero weight, got %v", brightWeight)
	}

	// Direct formula check, independent of the fixed sample.
	want := math.Exp(-brightDistance / (strength * strength))
	if math.Abs(brightWeight-want) > 1e-12 {
		t.Fatalf("weight formula: got %v want %v", brightWeight, want)
	}
}

// TestDenoiseRepeatingTextureIsDenoised checks that the repeated texture is
// preserved (and therefore denoised as a whole) while the bright block is kept
// separate from it.
func TestDenoiseRepeatingTextureIsDenoised(t *testing.T) {
	img := buildFixedGraySample()
	result, err := DenoiseGray(img, Params{PatchRadius: 1, SearchRadius: 5, Strength: 10})
	if err != nil {
		t.Fatal(err)
	}

	// Interior texture pixels only see identical same-phase patches, so they
	// must come out unchanged rather than being averaged towards the mean.
	for y := 0; y < fixedSize; y++ {
		for x := 0; x < 8; x++ {
			if got, want := result.GrayAt(x, y), img.GrayAt(x, y); got != want {
				t.Fatalf("texture changed at (%d,%d): got %v want %v", x, y, got, want)
			}
		}
	}
	// Interior bright pixels must not be pulled towards the dark texture.
	for y := 0; y < fixedSize; y++ {
		for x := 12; x < fixedSize; x++ {
			if got := result.GrayAt(x, y).Y; got != brightValue {
				t.Fatalf("bright block changed at (%d,%d): %d", x, y, got)
			}
		}
	}
}

func TestDenoiseRGBARepeatingTextureIsDenoised(t *testing.T) {
	img := buildFixedRGBASample()
	result, err := DenoiseRGBA(img, Params{PatchRadius: 1, SearchRadius: 5, Strength: 10})
	if err != nil {
		t.Fatal(err)
	}
	for y := 0; y < fixedSize; y++ {
		for x := 0; x < 8; x++ {
			if got, want := result.RGBAAt(x, y), img.RGBAAt(x, y); got != want {
				t.Fatalf("texture changed at (%d,%d): got %v want %v", x, y, got, want)
			}
		}
	}
	for y := 0; y < fixedSize; y++ {
		for x := 12; x < fixedSize; x++ {
			if got := result.RGBAAt(x, y); got.R != brightValue || got.G != brightValue || got.B != brightValue {
				t.Fatalf("bright block color changed at (%d,%d): %v", x, y, got)
			}
		}
	}
}

func TestDenoiseDoesNotMixAcrossStrongEdge(t *testing.T) {
	// A single bright block next to a dark background: because every patch that
	// touches the bright block has a huge distance, the bright pixels must keep
	// their value and the dark region must not be lightened.
	img := image.NewGray(image.Rect(0, 0, 15, 15))
	for y := 0; y < 15; y++ {
		for x := 0; x < 15; x++ {
			if x >= 10 {
				img.SetGray(x, y, color.Gray{Y: 255})
			} else {
				img.SetGray(x, y, color.Gray{Y: 0})
			}
		}
	}
	result, err := DenoiseGray(img, Params{PatchRadius: 1, SearchRadius: 4, Strength: 8})
	if err != nil {
		t.Fatal(err)
	}
	// Pixels at distance > patch radius + search radius from the edge never see
	// the opposite block, so they must stay exactly black / exactly white.
	for y := 0; y < 15; y++ {
		for x := 0; x <= 4; x++ {
			if got := result.GrayAt(x, y).Y; got != 0 {
				t.Fatalf("dark region lightened at (%d,%d): %d", x, y, got)
			}
		}
		for x := 14; x >= 10; x-- {
			if got := result.GrayAt(x, y).Y; got != 255 {
				t.Fatalf("bright region darkened at (%d,%d): %d", x, y, got)
			}
		}
	}
}

func TestDenoiseStrengthControlsSmoothing(t *testing.T) {
	// A two-level checkerboard. A larger strength averages the inversed
	// (opposite phase) patches more aggressively, so the result must move
	// towards the mean value 50.
	img := image.NewGray(image.Rect(0, 0, 8, 8))
	for y := 0; y < 8; y++ {
		for x := 0; x < 8; x++ {
			if (x+y)%2 == 0 {
				img.SetGray(x, y, color.Gray{Y: 0})
			} else {
				img.SetGray(x, y, color.Gray{Y: 100})
			}
		}
	}
	low, err := DenoiseGray(img, Params{PatchRadius: 1, SearchRadius: 3, Strength: 2})
	if err != nil {
		t.Fatal(err)
	}
	high, err := DenoiseGray(img, Params{PatchRadius: 1, SearchRadius: 3, Strength: 200})
	if err != nil {
		t.Fatal(err)
	}
	different := false
	for y := 0; y < 8; y++ {
		for x := 0; x < 8; x++ {
			if low.GrayAt(x, y) != high.GrayAt(x, y) {
				different = true
			}
			if high.GrayAt(x, y).Y > 100 {
				t.Fatalf("result out of range at (%d,%d): %d", x, y, high.GrayAt(x, y).Y)
			}
		}
	}
	if !different {
		t.Fatal("stronger smoothing should change the result")
	}

	// The smoothing direction must be towards the mean: at an interior 100
	// pixel the strong-strength result must be darker than the weak one.
	const px, py = 3, 4 // (3+4)%2 == 0 -> original value 100
	if low.GrayAt(px, py).Y != 100 {
		t.Fatalf("weak strength should keep the 100 pixel, got %d", low.GrayAt(px, py).Y)
	}
	if high.GrayAt(px, py).Y >= 100 {
		t.Fatalf("strong strength should average the 100 pixel towards the mean, got %d", high.GrayAt(px, py).Y)
	}
}

// TestDenoiseReducesNoiseOnRepeatingTexture adds deterministic pseudo-noise to
// the repeated texture and checks that denoising moves the image closer to the
// clean texture, without disturbing the sharp brightness boundary.
func TestDenoiseReducesNoiseOnRepeatingTexture(t *testing.T) {
	clean := buildFixedGraySample()
	noisy := image.NewGray(clean.Bounds())
	for y := 0; y < fixedSize; y++ {
		for x := 0; x < fixedSize; x++ {
			// Deterministic pattern in [-6, 6], no randomness involved.
			noise := ((x*5+y*11)%13 - 6)
			v := int(clean.GrayAt(x, y).Y) + noise
			noisy.SetGray(x, y, color.Gray{Y: uint8(utils.ClampInt(v, 0, 255))})
		}
	}
	result, err := DenoiseGray(noisy, Params{PatchRadius: 1, SearchRadius: 5, Strength: 12})
	if err != nil {
		t.Fatal(err)
	}
	noisyError := meanAbsError(clean, noisy)
	denoisedError := meanAbsError(clean, result)
	if denoisedError >= noisyError {
		t.Fatalf("denoising should reduce the error: noisy %v, denoised %v", noisyError, denoisedError)
	}
}

// meanAbsError returns the mean absolute pixel difference, ignoring the two
// columns adjacent to the brightness boundary where any patch based filter is
// expected to transition.
func meanAbsError(a, b *image.Gray) float64 {
	sum := 0.0
	count := 0
	for y := 0; y < fixedSize; y++ {
		for x := 0; x < fixedSize; x++ {
			if x >= brightBlockStart-1 && x <= brightBlockStart {
				continue
			}
			d := float64(a.GrayAt(x, y).Y) - float64(b.GrayAt(x, y).Y)
			if d < 0 {
				d = -d
			}
			sum += d
			count++
		}
	}
	return sum / float64(count)
}

func TestDenoisePreservesBoundsAndAlpha(t *testing.T) {
	// A non-zero origin exercises the use of Bounds() rather than assuming (0,0).
	rect := image.Rect(3, 5, 13, 12)
	img := image.NewRGBA(rect)
	for y := rect.Min.Y; y < rect.Max.Y; y++ {
		for x := rect.Min.X; x < rect.Max.X; x++ {
			alpha := uint8((x*7 + y*3) % 256)
			img.SetRGBA(x, y, color.RGBA{R: 10, G: 20, B: 30, A: alpha})
		}
	}
	result, err := DenoiseRGBA(img, Params{PatchRadius: 1, SearchRadius: 2, Strength: 12})
	if err != nil {
		t.Fatal(err)
	}
	if result.Bounds() != rect {
		t.Fatalf("bounds changed: got %v want %v", result.Bounds(), rect)
	}
	for y := rect.Min.Y; y < rect.Max.Y; y++ {
		for x := rect.Min.X; x < rect.Max.X; x++ {
			wantAlpha := img.RGBAAt(x, y).A
			if got := result.RGBAAt(x, y).A; got != wantAlpha {
				t.Fatalf("alpha changed at (%d,%d): got %d want %d", x, y, got, wantAlpha)
			}
			// The RGB channels are constant, so they must be unchanged too.
			got := result.RGBAAt(x, y)
			if got.R != 10 || got.G != 20 || got.B != 30 {
				t.Fatalf("constant color changed at (%d,%d): %v", x, y, got)
			}
		}
	}
}

func TestDenoiseDoesNotModifyInput(t *testing.T) {
	img := buildFixedGraySample()
	original := make([]uint8, len(img.Pix))
	copy(original, img.Pix)
	if _, err := DenoiseGray(img, Params{PatchRadius: 1, SearchRadius: 3, Strength: 10}); err != nil {
		t.Fatal(err)
	}
	for i := range original {
		if original[i] != img.Pix[i] {
			t.Fatalf("input gray image was modified at index %d", i)
		}
	}

	rgba := buildFixedRGBASample()
	originalRGBA := make([]uint8, len(rgba.Pix))
	copy(originalRGBA, rgba.Pix)
	if _, err := DenoiseRGBA(rgba, Params{PatchRadius: 1, SearchRadius: 3, Strength: 10}); err != nil {
		t.Fatal(err)
	}
	for i := range originalRGBA {
		if originalRGBA[i] != rgba.Pix[i] {
			t.Fatalf("input RGBA image was modified at index %d", i)
		}
	}
}

func TestDenoiseSearchWindowOutOfBoundsIsTruncated(t *testing.T) {
	// A huge search radius on a small image must simply consider every pixel and
	// must not panic or read out of bounds.
	img := buildFixedGraySample()
	result, err := DenoiseGray(img, Params{PatchRadius: 1, SearchRadius: 1000, Strength: 10})
	if err != nil {
		t.Fatal(err)
	}
	if result.Bounds() != img.Bounds() {
		t.Fatal("bounds changed")
	}
	// The trivially truncated window must not pull bright pixels into the
	// texture or vice versa.
	for y := 0; y < fixedSize; y++ {
		for x := 12; x < fixedSize; x++ {
			if got := result.GrayAt(x, y).Y; got != brightValue {
				t.Fatalf("bright block changed at (%d,%d): %d", x, y, got)
			}
		}
	}
}

func TestDenoiseEmptyImage(t *testing.T) {
	empty := image.NewGray(image.Rect(0, 0, 0, 0))
	result, err := DenoiseGray(empty, Params{PatchRadius: 1, SearchRadius: 2, Strength: 5})
	if err != nil {
		t.Fatal(err)
	}
	if !result.Bounds().Empty() {
		t.Fatal("empty image should produce an empty result")
	}
}

func TestDenoiseInvalidParams(t *testing.T) {
	img := image.NewGray(image.Rect(0, 0, 3, 3))
	cases := []struct {
		name   string
		params Params
	}{
		{"negative patch radius", Params{PatchRadius: -1, SearchRadius: 1, Strength: 1}},
		{"negative search radius", Params{PatchRadius: 1, SearchRadius: -1, Strength: 1}},
		{"zero strength", Params{PatchRadius: 1, SearchRadius: 1, Strength: 0}},
		{"negative strength", Params{PatchRadius: 1, SearchRadius: 1, Strength: -1}},
		{"nan strength", Params{PatchRadius: 1, SearchRadius: 1, Strength: math.NaN()}},
		{"infinite strength", Params{PatchRadius: 1, SearchRadius: 1, Strength: math.Inf(1)}},
		{"oversized radius", Params{PatchRadius: maxRadius + 1, SearchRadius: 1, Strength: 1}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if _, err := DenoiseGray(img, c.params); err == nil {
				t.Fatal("expected an error for invalid parameters")
			}
			if _, err := DenoiseRGBA(image.NewRGBA(image.Rect(0, 0, 3, 3)), c.params); err == nil {
				t.Fatal("expected an error for invalid parameters")
			}
		})
	}
}

func TestDenoiseNilImage(t *testing.T) {
	if _, err := DenoiseGray(nil, Params{PatchRadius: 1, SearchRadius: 1, Strength: 1}); err == nil {
		t.Fatal("expected an error for a nil gray image")
	}
	if _, err := DenoiseRGBA(nil, Params{PatchRadius: 1, SearchRadius: 1, Strength: 1}); err == nil {
		t.Fatal("expected an error for a nil RGBA image")
	}
}

func TestDenoiseDeterministic(t *testing.T) {
	img := buildFixedGraySample()
	params := Params{PatchRadius: 1, SearchRadius: 3, Strength: 10}
	first, err := DenoiseGray(img, params)
	if err != nil {
		t.Fatal(err)
	}
	second, err := DenoiseGray(img, params)
	if err != nil {
		t.Fatal(err)
	}
	utils.CompareGrayImages(t, first, second)
}

// -------------------------------------Benchmarks------------------------------------

func BenchmarkDenoiseGray(b *testing.B) {
	img := buildFixedGraySample()
	params := Params{PatchRadius: 1, SearchRadius: 3, Strength: 10}
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := DenoiseGray(img, params); err != nil {
			b.Fatal(err)
		}
	}
}
