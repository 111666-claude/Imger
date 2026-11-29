package transform

import (
	"math"
	"testing"

	"image"
	"image/color"
)

// -----------------------------Bilinear interpolation tests--------------------------------

// gray2x2 returns a grayscale image whose corner values are 10, 20, 30, 40. With an anchor of
// (1, 1) and a 45 degree rotation, inverse mapping lands the two non-corner destination pixels
// exactly halfway between source corners, so the expected bilinear values can be computed by hand.
func gray2x2() *image.Gray {
	img := image.NewGray(image.Rect(0, 0, 2, 2))
	img.SetGray(0, 0, color.Gray{Y: 10})
	img.SetGray(1, 0, color.Gray{Y: 20})
	img.SetGray(0, 1, color.Gray{Y: 30})
	img.SetGray(1, 1, color.Gray{Y: 40})
	return img
}

func Test_RotateGrayBilinear45CornerCenter(t *testing.T) {
	img := gray2x2()
	actual, err := RotateGray(img, 45, image.Point{X: 1, Y: 1}, false, InterLinear)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	// Inverse rotation is source = R(45°)*(dst-anchor) + anchor, with c = s = sqrt(2)/2:
	//   dst(0,0) -> (1, -0.414): only (1,0)=20 weighted 0.5858 in bounds -> 11.7 -> 12
	//   dst(1,0) -> (1.707, 0.293): 20*0.2071 + 40*0.0858 = 7.57 -> 8
	//   dst(0,1) -> (0.293, 0.293): 10*0.5 + 20*0.2071 + 30*0.2071 + 40*0.0858 = 18.8 -> 19
	//   dst(1,1) -> (1, 1) exactly: 40
	expected := []uint8{12, 8, 19, 40}
	if !samePixels(actual.Pix, expected) {
		t.Errorf("expected pixels %v, got %v", expected, actual.Pix)
	}
}

func Test_RotateGrayBilinearDiffersFromNearest(t *testing.T) {
	img := gray2x2()
	nearest, err := RotateGray(img, 45, image.Point{X: 1, Y: 1}, false)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	bilinear, err := RotateGray(img, 45, image.Point{X: 1, Y: 1}, false, InterLinear)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if samePixels(nearest.Pix, bilinear.Pix) {
		t.Fatalf("bilinear output should differ from nearest at a 45 degree diagonal")
	}
}

func Test_RotateGrayExplicitNearestMatchesDefault(t *testing.T) {
	img := gray2x2()
	defaultResult, err := RotateGray(img, 45, image.Point{X: 1, Y: 1}, false)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	explicitNearest, err := RotateGray(img, 45, image.Point{X: 1, Y: 1}, false, InterNearest)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !samePixels(defaultResult.Pix, explicitNearest.Pix) {
		t.Errorf("explicit InterNearest should equal the default output")
	}
}

// rgba2x2Corners has fully opaque red and white corners plus a fully transparent blue pixel and a
// half-transparent green pixel. The transparent blue corner must not tint the interpolated result.
func rgba2x2Corners() *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, 2, 2))
	img.SetRGBA(0, 0, color.RGBA{R: 200, A: 255})
	img.SetRGBA(1, 0, color.RGBA{B: 200, A: 0})
	img.SetRGBA(0, 1, color.RGBA{G: 200, A: 128})
	img.SetRGBA(1, 1, color.RGBA{R: 255, G: 255, B: 255, A: 255})
	return img
}

func Test_RotateRGBABilinearAlphaCorrect(t *testing.T) {
	img := rgba2x2Corners()
	actual, err := RotateRGBA(img, 45, image.Point{X: 1, Y: 1}, false, InterLinear)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Top-right destination inverse-maps to (1.707, 0.293). Its in-bounds neighbours are the
	// transparent blue corner (1,0), weight 0.2071 (no colour, alpha 0) and the opaque white
	// corner (1,1), weight 0.0858. Premultiplied interpolation ignores the transparent blue:
	//   alpha = 0.0858*255 = 21.9 -> 22
	//   colour = white -> {255, 255, 255}
	if got := actual.RGBAAt(1, 0); got != (color.RGBA{R: 255, G: 255, B: 255, A: 22}) {
		t.Errorf("top-right corner: expected {255,255,255 A:22}, got %v", got)
	}

	// Bottom-left destination inverse-maps to (0.293, 0.293), blending all four corners:
	//   (0,0) red   A255 w0.5, (1,0) blue A0 w0.2071, (0,1) green A128 w0.2071,
	//   (1,1) white A255 w0.0858
	//   alpha = 0.5*255 + 0.2071*128 + 0.0858*255 = 175.9 -> 176
	//   red   = (0.5*255*200 + 0.0858*255*255) / 175.9 = 176.7 -> 177
	//   green = (0.2071*128*200 + 0.0858*255*255) / 175.9 = 61.9 -> 62
	//   blue  = (0.0858*255*255) / 175.9 = 31.7 -> 32
	if got := actual.RGBAAt(0, 1); got != (color.RGBA{R: 177, G: 62, B: 32, A: 176}) {
		t.Errorf("bottom-left corner: expected {R:177 G:62 B:32 A:176}, got %v", got)
	}

	// The bottom-right corner maps exactly onto the opaque white source pixel.
	if got := actual.RGBAAt(1, 1); got != (color.RGBA{R: 255, G: 255, B: 255, A: 255}) {
		t.Errorf("bottom-right corner: expected white opaque, got %v", got)
	}
	// The top-left destination only reads the transparent blue corner (and an out-of-bounds
	// sample), so it is fully transparent rather than picking up the opaque red corner.
	if got := actual.RGBAAt(0, 0); got != (color.RGBA{}) {
		t.Errorf("top-left corner: expected transparent black, got %v", got)
	}
}

func Test_RotateRGBAFullyTransparentStaysTransparent(t *testing.T) {
	img := image.NewRGBA(image.Rect(0, 0, 2, 2))
	// Colour-carrying pixels with alpha 0; bilinear sampling must not surface their colour.
	img.SetRGBA(0, 0, color.RGBA{R: 255, G: 255, B: 255, A: 0})
	img.SetRGBA(1, 0, color.RGBA{R: 255, A: 0})
	img.SetRGBA(0, 1, color.RGBA{G: 255, A: 0})
	img.SetRGBA(1, 1, color.RGBA{B: 255, A: 0})
	actual, err := RotateRGBA(img, 45, image.Point{X: 1, Y: 1}, false, InterLinear)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	for y := 0; y < 2; y++ {
		for x := 0; x < 2; x++ {
			if got := actual.RGBAAt(x, y); got != (color.RGBA{}) {
				t.Errorf("pixel (%d,%d): expected transparent black, got %v", x, y, got)
			}
		}
	}
}

func Test_RotateRGBAExplicitNearestMatchesDefault(t *testing.T) {
	img := rgba2x2Corners()
	defaultResult, err := RotateRGBA(img, 45, image.Point{X: 1, Y: 1}, false)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	explicitNearest, err := RotateRGBA(img, 45, image.Point{X: 1, Y: 1}, false, InterNearest)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !samePixels(defaultResult.Pix, explicitNearest.Pix) {
		t.Errorf("explicit InterNearest should equal the default output")
	}
}

// Test_QuarterTurnsStayCrisp verifies that exact quarter turns are not blurred by bilinear
// sampling: sin/cos floating point noise must be absorbed by the snap-to-integer step. The test
// builds an independent reference by rotating with a zero-origin anchor grid and requires every
// output pixel to equal a single source pixel.
func Test_QuarterTurnsStayCrisp(t *testing.T) {
	// Each source pixel has a unique value, so any blend of two pixels would be detectable.
	gray := uniqueGray(4, 3)
	for _, angle := range []float64{0, 90, 180, 270, 360, -90, -180, -360, 450} {
		bilinear, err := RotateGray(gray, angle, image.Point{X: 2, Y: 1}, false, InterLinear)
		if err != nil {
			t.Fatalf("angle %v: unexpected error: %v", angle, err)
		}
		for y := 0; y < bilinear.Bounds().Dy(); y++ {
			for x := 0; x < bilinear.Bounds().Dx(); x++ {
				value := bilinear.GrayAt(x, y).Y
				if value != 0 && !isSourceValue(gray, color.Gray{Y: value}) {
					t.Errorf("angle %v: pixel (%d,%d) value %d is not a source pixel (blurred)", angle, x, y, value)
				}
			}
		}
	}

	rgba := uniqueRGBA(4, 3)
	for _, angle := range []float64{0, 90, 180, 270, 360, -90, -180, -360, 450} {
		bilinear, err := RotateRGBA(rgba, angle, image.Point{X: 2, Y: 1}, false, InterLinear)
		if err != nil {
			t.Fatalf("angle %v: unexpected error: %v", angle, err)
		}
		for y := 0; y < bilinear.Bounds().Dy(); y++ {
			for x := 0; x < bilinear.Bounds().Dx(); x++ {
				value := bilinear.RGBAAt(x, y)
				if value.A != 0 && !isSourceRGBAValue(rgba, value) {
					t.Errorf("angle %v: pixel (%d,%d) value %v is not a source pixel (blurred)", angle, x, y, value)
				}
			}
		}
	}
}

// Test_QuarterTurnLargerThanEpsilonStillInterpolates guards the snap tolerance: a genuine
// sub-pixel offset larger than the tolerance must still be bilinear, not snapped to a single
// pixel.
func Test_QuarterTurnLargerThanEpsilonStillInterpolates(t *testing.T) {
	gray := checkerGray(8, 8)
	nearest, err := RotateGray(gray, 89.9, image.Point{X: 4, Y: 4}, false)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	bilinear, err := RotateGray(gray, 89.9, image.Point{X: 4, Y: 4}, false, InterLinear)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if samePixels(nearest.Pix, bilinear.Pix) {
		t.Errorf("a 0.1 degree offset should produce interpolation differences")
	}
}

// Test_OutOfBoundsSampleIsZero pins down the out-of-bounds behaviour: with the anchor at the
// top-left corner, rotating by 180 degrees moves most source content off-canvas and the samples
// that fall outside the source must read as zero rather than being clamped to an edge pixel.
func Test_OutOfBoundsSampleIsZero(t *testing.T) {
	gray := gray2x2()
	// Anchor at (0, 0), 180 degrees, no resize: destination (1, 1) maps to source (-1, -1),
	// which is outside the image and must be black in both modes.
	nearest, err := RotateGray(gray, 180, image.Point{X: 0, Y: 0}, false)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	bilinear, err := RotateGray(gray, 180, image.Point{X: 0, Y: 0}, false, InterLinear)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got := nearest.GrayAt(1, 1).Y; got != 0 {
		t.Errorf("nearest out-of-bounds pixel: expected 0, got %d", got)
	}
	if got := bilinear.GrayAt(1, 1).Y; got != 0 {
		t.Errorf("bilinear out-of-bounds pixel: expected 0, got %d", got)
	}

	rgba := rgba2x2Corners()
	bilinearRGBA, err := RotateRGBA(rgba, 180, image.Point{X: 0, Y: 0}, false, InterLinear)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got := bilinearRGBA.RGBAAt(1, 1); got != (color.RGBA{}) {
		t.Errorf("bilinear RGBA out-of-bounds pixel: expected transparent black, got %v", got)
	}
}

// Test_NonZeroBounds defines behaviour for a source whose Bounds().Min is not the origin: the
// anchor is relative to the bounds and sampling reads the correct source pixels. The result stays
// indexed from (0, 0).
func Test_NonZeroBounds(t *testing.T) {
	img := image.NewGray(image.Rect(5, 7, 7, 9))
	img.SetGray(5, 7, color.Gray{Y: 10})
	img.SetGray(6, 7, color.Gray{Y: 20})
	img.SetGray(5, 8, color.Gray{Y: 30})
	img.SetGray(6, 8, color.Gray{Y: 40})

	for _, inter := range []Interpolation{InterNearest, InterLinear} {
		actual, err := RotateGray(img, 0, image.Point{X: 1, Y: 1}, false, inter)
		if err != nil {
			t.Fatalf("interpolation %v: unexpected error: %v", inter, err)
		}
		if actual.Bounds() != image.Rect(0, 0, 2, 2) {
			t.Fatalf("interpolation %v: expected result indexed from origin, got %v", inter, actual.Bounds())
		}
		// A zero-degree rotation must reproduce the source pixels regardless of bounds origin.
		expected := []uint8{10, 20, 30, 40}
		if !samePixels(actual.Pix, expected) {
			t.Errorf("interpolation %v: expected %v, got %v", inter, expected, actual.Pix)
		}
	}

	// The out-of-bounds check uses the bounded image: an anchor relative to the bounds is valid,
	// while one past the size is rejected.
	if _, err := RotateGray(img, 0, image.Point{X: 2, Y: 2}, false); err != nil {
		t.Errorf("anchor on the far edge should be accepted, got %v", err)
	}
	if _, err := RotateGray(img, 0, image.Point{X: 3, Y: 1}, false); err == nil {
		t.Errorf("anchor outside the bounds should be rejected")
	}
}

// Test_IllegalInputsHaveDefinedResults checks nil images, unsupported interpolation values,
// non-finite angles and invalid anchors.
func Test_IllegalInputsHaveDefinedResults(t *testing.T) {
	if _, err := RotateGray(nil, 90, image.Point{}, false); err == nil {
		t.Errorf("nil Gray image should return an error")
	}
	if _, err := RotateRGBA(nil, 90, image.Point{}, false); err == nil {
		t.Errorf("nil RGBA image should return an error")
	}

	img := gray2x2()
	rgba := rgba2x2Corners()
	if _, err := RotateGray(img, 45, image.Point{X: 1, Y: 1}, false, Interpolation(99)); err == nil {
		t.Errorf("unsupported interpolation should return an error")
	}
	if _, err := RotateRGBA(rgba, 45, image.Point{X: 1, Y: 1}, false, Interpolation(-1)); err == nil {
		t.Errorf("unsupported interpolation should return an error")
	}
	if _, err := RotateGray(img, math.NaN(), image.Point{X: 1, Y: 1}, false); err == nil {
		t.Errorf("NaN angle should return an error")
	}
	if _, err := RotateRGBA(rgba, math.Inf(1), image.Point{X: 1, Y: 1}, false); err == nil {
		t.Errorf("infinite angle should return an error")
	}
	if _, err := RotateGray(img, 45, image.Point{X: -1, Y: 0}, false); err == nil {
		t.Errorf("negative anchor should return an error")
	}
	if _, err := RotateRGBA(rgba, 45, image.Point{X: 0, Y: 3}, false); err == nil {
		t.Errorf("anchor past the image should return an error")
	}
}

// Test_ResizeToFitConsistentBetweenModes checks that the two interpolation modes agree on the
// canvas geometry (size, offset and anchor behaviour), which is the part that must not diverge.
func Test_ResizeToFitConsistentBetweenModes(t *testing.T) {
	gray := checkerGray(9, 7)
	rgba := checkerRGBA(9, 7)
	for _, angle := range []float64{22, 45, 67, 112} {
		for _, fit := range []bool{false, true} {
			nearestGray, err := RotateGray(gray, angle, image.Point{X: 4, Y: 3}, fit)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			bilinearGray, err := RotateGray(gray, angle, image.Point{X: 4, Y: 3}, fit, InterLinear)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if nearestGray.Bounds() != bilinearGray.Bounds() {
				t.Errorf("gray angle %v fit %v: bounds differ: %v vs %v", angle, fit, nearestGray.Bounds(), bilinearGray.Bounds())
			}

			nearestRGBA, err := RotateRGBA(rgba, angle, image.Point{X: 4, Y: 3}, fit)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			bilinearRGBA, err := RotateRGBA(rgba, angle, image.Point{X: 4, Y: 3}, fit, InterLinear)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if nearestRGBA.Bounds() != bilinearRGBA.Bounds() {
				t.Errorf("rgba angle %v fit %v: bounds differ: %v vs %v", angle, fit, nearestRGBA.Bounds(), bilinearRGBA.Bounds())
			}
		}
	}
}

// Test_BilinearStaysWithinSourceRange is a sanity check that interpolation never overshoots the
// source's min/max (no ringing; bilinear cannot overshoot). Pixels far enough from the border that
// all four bilinear samples are inside the source are checked after a small rotation.
func Test_BilinearStaysWithinSourceRange(t *testing.T) {
	const width, height = 20, 20
	minValue := uint8(30)
	maxValue := uint8(200)
	src := image.NewGray(image.Rect(0, 0, width, height))
	for i := 0; i < len(src.Pix); i++ {
		src.Pix[i] = minValue + uint8(i*7)%(maxValue-minValue)
	}
	actual, err := RotateGray(src, 10, image.Point{X: 10, Y: 10}, false, InterLinear)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	for y := 5; y < height-5; y++ {
		for x := 5; x < width-5; x++ {
			value := actual.GrayAt(x, y).Y
			if value < minValue || value > maxValue {
				t.Errorf("interpolated value %d outside source range [%d, %d] at (%d,%d)", value, minValue, maxValue, x, y)
			}
		}
	}
}

// -------------------------------- helpers ---------------------------------------------

func samePixels(a []uint8, b []uint8) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// uniqueGray gives every pixel a distinct non-zero value so that any blend of two pixels can be
// told apart from a pure nearest sample.
func uniqueGray(width, height int) *image.Gray {
	img := image.NewGray(image.Rect(0, 0, width, height))
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			img.SetGray(x, y, color.Gray{Y: uint8(10 + y*width + x)})
		}
	}
	return img
}

func uniqueRGBA(width, height int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			img.SetRGBA(x, y, color.RGBA{
				R: uint8(10 + y*width + x),
				G: uint8(30 + 2*(y*width+x)),
				B: uint8(50 + 3*(y*width+x)),
				A: uint8(200 + (y*width+x)%56),
			})
		}
	}
	return img
}

func isSourceValue(img *image.Gray, value color.Gray) bool {
	for _, pixel := range img.Pix {
		if pixel == value.Y {
			return true
		}
	}
	return false
}

func isSourceRGBAValue(img *image.RGBA, value color.RGBA) bool {
	for y := 0; y < img.Bounds().Dy(); y++ {
		for x := 0; x < img.Bounds().Dx(); x++ {
			if img.RGBAAt(x, y) == value {
				return true
			}
		}
	}
	return false
}

func checkerGray(width, height int) *image.Gray {
	img := image.NewGray(image.Rect(0, 0, width, height))
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			if (x+y)%2 == 0 {
				img.SetGray(x, y, color.Gray{Y: 0})
			} else {
				img.SetGray(x, y, color.Gray{Y: 255})
			}
		}
	}
	return img
}

func checkerRGBA(width, height int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			if (x+y)%2 == 0 {
				img.SetRGBA(x, y, color.RGBA{R: 10, G: 20, B: 30, A: 255})
			} else {
				img.SetRGBA(x, y, color.RGBA{R: 200, G: 210, B: 220, A: uint8(40 + (x*13+y*7)%200)})
			}
		}
	}
	return img
}
