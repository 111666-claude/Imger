package colortransfer

import (
	"image"
	"image/color"
	"math"
	"os"
	"testing"

	"github.com/ernyoke/imger/imgio"
)

// ----------------------------------- helpers -----------------------------------

// rgbaWithBounds builds an RGBA image with the given bounds from an RGB triplet list (row major order). Each triplet
// is extended with a fully opaque alpha value.
func rgbaWithBounds(bounds image.Rectangle, rgb ...uint8) *image.RGBA {
	img := image.NewRGBA(bounds)
	index := 0
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			img.SetRGBA(x, y, color.RGBA{R: rgb[index], G: rgb[index+1], B: rgb[index+2], A: 255})
			index += 3
		}
	}
	return img
}

func rgba2x2(rgb ...uint8) *image.RGBA {
	return rgbaWithBounds(image.Rect(0, 0, 2, 2), rgb...)
}

// statsApprox checks whether two channel statistics are close to each other. CIELAB values are quantized back to 8
// bit sRGB in the output, therefore a tolerance greater than the quantization error is used.
func statsApprox(t *testing.T, expected, actual [3]channelStats, label string) {
	t.Helper()
	for c := 0; c < 3; c++ {
		if math.Abs(expected[c].mean-actual[c].mean) > 1.5 {
			t.Errorf("%s channel %d: expected mean %.4f, got %.4f", label, c, expected[c].mean, actual[c].mean)
		}
		if math.Abs(expected[c].stdDev-actual[c].stdDev) > 1.5 {
			t.Errorf("%s channel %d: expected stdDev %.4f, got %.4f", label, c, expected[c].stdDev, actual[c].stdDev)
		}
	}
}

// snapshotPix returns a copy of the raw pixel buffer of an RGBA image.
func snapshotPix(img *image.RGBA) []uint8 {
	snapshot := make([]uint8, len(img.Pix))
	copy(snapshot, img.Pix)
	return snapshot
}

// ----------------------------------- unit tests -----------------------------------

func Test_TransferRGBA_StrengthZeroIsIdentity(t *testing.T) {
	source := rgba2x2(20, 110, 200, 40, 130, 220, 60, 150, 240, 80, 170, 250)
	sourcePix := snapshotPix(source)

	result, err := TransferRGBA(source, rgba2x2(200, 30, 30, 220, 50, 50, 240, 70, 70, 250, 90, 90), 0.0)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !result.Bounds().Eq(source.Bounds()) {
		t.Fatalf("expected bounds %v, got %v", source.Bounds(), result.Bounds())
	}
	for i := range sourcePix {
		if result.Pix[i] != sourcePix[i] {
			t.Fatalf("strength 0.0 should be the identity output, difference at byte %d: expected %d, got %d",
				i, sourcePix[i], result.Pix[i])
		}
	}
}

func Test_TransferRGBA_TwoColorBlocksMatchReferenceDistribution(t *testing.T) {
	// Two color blocks: a cool source image and a warm reference image.
	source := rgba2x2(30, 80, 180, 30, 80, 180, 90, 160, 220, 90, 160, 220)
	reference := rgba2x2(210, 90, 60, 210, 90, 60, 240, 170, 90, 240, 170, 90)

	result, err := TransferRGBA(source, reference, 1.0)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	sourceStats, _ := labStats(source)
	referenceStats, _ := labStats(reference)
	resultStats, visibleCount := labStats(result)
	if visibleCount != 4 {
		t.Fatalf("expected 4 visible pixels, got %d", visibleCount)
	}

	// Full transfer: the output statistics have to move onto the reference distribution in every channel.
	statsApprox(t, referenceStats, resultStats, "full transfer")
	for c := 0; c < 3; c++ {
		if math.Abs(resultStats[c].mean-referenceStats[c].mean) >=
			math.Abs(sourceStats[c].mean-referenceStats[c].mean) {
			t.Errorf("channel %d mean did not move towards the reference: source %.4f, reference %.4f, result %.4f",
				c, sourceStats[c].mean, referenceStats[c].mean, resultStats[c].mean)
		}
		if math.Abs(resultStats[c].stdDev-referenceStats[c].stdDev) >=
			math.Abs(sourceStats[c].stdDev-referenceStats[c].stdDev) {
			t.Errorf("channel %d stdDev did not move towards the reference: source %.4f, reference %.4f, result %.4f",
				c, sourceStats[c].stdDev, referenceStats[c].stdDev, resultStats[c].stdDev)
		}
	}

	// Half transfer: the output statistics should sit between source and reference.
	half, err := TransferRGBA(source, reference, 0.5)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	halfStats, _ := labStats(half)
	for c := 0; c < 3; c++ {
		expectedMean := sourceStats[c].mean + 0.5*(referenceStats[c].mean-sourceStats[c].mean)
		if math.Abs(halfStats[c].mean-expectedMean) > 1.5 {
			t.Errorf("channel %d half strength mean: expected %.4f, got %.4f", c, expectedMean, halfStats[c].mean)
		}
		expectedStd := sourceStats[c].stdDev + 0.5*(referenceStats[c].stdDev-sourceStats[c].stdDev)
		if math.Abs(halfStats[c].stdDev-expectedStd) > 1.5 {
			t.Errorf("channel %d half strength stdDev: expected %.4f, got %.4f", c, expectedStd, halfStats[c].stdDev)
		}
	}
}

func Test_TransferRGBA_PreservesSizeAndAlpha(t *testing.T) {
	source := &image.RGBA{
		Rect:   image.Rect(0, 0, 2, 2),
		Stride: 2 * 4,
		Pix: []uint8{
			30, 80, 180, 0,
			30, 80, 180, 128,
			90, 160, 220, 200,
			90, 160, 220, 255,
		},
	}
	reference := rgba2x2(210, 90, 60, 210, 90, 60, 240, 170, 90, 240, 170, 90)
	transparentRGB := [3]uint8{source.Pix[0], source.Pix[1], source.Pix[2]}

	result, err := TransferRGBA(source, reference, 1.0)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !result.Bounds().Eq(source.Bounds()) {
		t.Fatalf("expected bounds %v, got %v", source.Bounds(), result.Bounds())
	}
	for y := 0; y < 2; y++ {
		for x := 0; x < 2; x++ {
			if result.RGBAAt(x, y).A != source.RGBAAt(x, y).A {
				t.Errorf("alpha changed at (%d, %d): expected %d, got %d",
					x, y, source.RGBAAt(x, y).A, result.RGBAAt(x, y).A)
			}
		}
	}
	// The fully transparent pixel must be excluded from the statistics and keep its original color values.
	transparent := result.RGBAAt(0, 0)
	if transparent.R != transparentRGB[0] || transparent.G != transparentRGB[1] || transparent.B != transparentRGB[2] {
		t.Errorf("transparent pixel RGB changed: expected %v, got [%d %d %d]",
			transparentRGB, transparent.R, transparent.G, transparent.B)
	}

	// Statistics are computed from the three visible pixels only.
	_, count := labStats(source)
	if count != 3 {
		t.Errorf("expected 3 visible pixels to participate in the statistics, got %d", count)
	}
}

func Test_TransferRGBA_ConstantImage(t *testing.T) {
	source := rgba2x2(40, 120, 200, 40, 120, 200, 40, 120, 200, 40, 120, 200)
	reference := rgba2x2(200, 60, 40, 200, 60, 40, 200, 60, 40, 200, 60, 40)

	result, err := TransferRGBA(source, reference, 1.0)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// A constant source stays constant and moves onto the constant reference color without producing NaN values.
	first := result.RGBAAt(0, 0)
	for y := 0; y < 2; y++ {
		for x := 0; x < 2; x++ {
			pixel := result.RGBAAt(x, y)
			if pixel != first {
				t.Errorf("constant image should stay constant, pixel at (%d,%d) is %v, expected %v", x, y, pixel, first)
			}
			if pixel.R == 0 && pixel.G == 0 && pixel.B == 0 {
				t.Errorf("pixel (%d,%d) collapsed to black, likely a NaN from a zero variance channel", x, y)
			}
		}
	}
	referenceLab, _ := labStats(reference)
	resultLab, _ := labStats(result)
	statsApprox(t, referenceLab, resultLab, "constant image")
}

func Test_TransferRGBA_ZeroVarianceChannel(t *testing.T) {
	// Grayscale pixels have constant a* and b* (zero variance), only L* varies.
	source := rgba2x2(40, 40, 40, 40, 40, 40, 200, 200, 200, 200, 200, 200)
	reference := rgba2x2(60, 60, 60, 60, 60, 60, 180, 180, 180, 180, 180, 180)

	result, err := TransferRGBA(source, reference, 1.0)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	for y := 0; y < 2; y++ {
		for x := 0; x < 2; x++ {
			pixel := result.RGBAAt(x, y)
			if pixel.R == 0 && pixel.G == 0 && pixel.B == 0 {
				t.Errorf("pixel (%d,%d) collapsed to black, likely a NaN from a zero variance channel", x, y)
			}
			// The zero variance chromatic channels remain neutral.
			if pixel.R != pixel.G || pixel.G != pixel.B {
				t.Errorf("neutral pixel at (%d,%d) gained chroma: %v", x, y, pixel)
			}
		}
	}
	referenceStats, _ := labStats(reference)
	resultStats, _ := labStats(result)
	statsApprox(t, referenceStats, resultStats, "zero variance channels")
}

func Test_TransferRGBA_NonZeroBounds(t *testing.T) {
	bounds := image.Rect(5, 7, 7, 9)
	source := rgbaWithBounds(bounds, 30, 80, 180, 30, 80, 180, 90, 160, 220, 90, 160, 220)
	reference := rgbaWithBounds(bounds, 210, 90, 60, 210, 90, 60, 240, 170, 90, 240, 170, 90)

	result, err := TransferRGBA(source, reference, 1.0)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !result.Bounds().Eq(bounds) {
		t.Fatalf("expected bounds %v, got %v", bounds, result.Bounds())
	}
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			if result.RGBAAt(x, y).A != 255 {
				t.Errorf("alpha changed at (%d,%d)", x, y)
			}
		}
	}
	referenceStats, _ := labStats(reference)
	resultStats, count := labStats(result)
	if count != 4 {
		t.Fatalf("expected 4 visible pixels, got %d", count)
	}
	statsApprox(t, referenceStats, resultStats, "non-zero bounds")
}

func Test_TransferRGBA_DoesNotModifyInputs(t *testing.T) {
	source := rgba2x2(30, 80, 180, 30, 80, 180, 90, 160, 220, 90, 160, 220)
	reference := rgba2x2(210, 90, 60, 210, 90, 60, 240, 170, 90, 240, 170, 90)
	sourceBefore := snapshotPix(source)
	referenceBefore := snapshotPix(reference)

	if _, err := TransferRGBA(source, reference, 1.0); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	for i := range sourceBefore {
		if source.Pix[i] != sourceBefore[i] {
			t.Fatalf("source image was modified at byte %d", i)
		}
		if reference.Pix[i] != referenceBefore[i] {
			t.Fatalf("reference image was modified at byte %d", i)
		}
	}
}

func Test_TransferRGBA_InvalidInputs(t *testing.T) {
	valid := rgba2x2(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
	if _, err := TransferRGBA(nil, valid, 1.0); err == nil {
		t.Error("expected an error for a nil source image")
	}
	if _, err := TransferRGBA(valid, nil, 1.0); err == nil {
		t.Error("expected an error for a nil reference image")
	}
	if _, err := TransferRGBA(valid, valid, -0.1); err == nil {
		t.Error("expected an error for a negative strength")
	}
	if _, err := TransferRGBA(valid, valid, math.NaN()); err == nil {
		t.Error("expected an error for a NaN strength")
	}
	if _, err := TransferRGBA(valid, valid, math.Inf(1)); err == nil {
		t.Error("expected an error for an infinite strength")
	}

	// A reference containing only transparent pixels cannot provide any statistics.
	transparent := image.NewRGBA(image.Rect(0, 0, 2, 2))
	if _, err := TransferRGBA(valid, transparent, 1.0); err == nil {
		t.Error("expected an error when the reference has no visible pixels")
	}

	// A fully transparent source has no visible pixels either; return an identical copy instead of failing.
	result, err := TransferRGBA(transparent, valid, 1.0)
	if err != nil {
		t.Fatalf("unexpected error for a fully transparent source: %v", err)
	}
	if !result.Bounds().Eq(transparent.Bounds()) {
		t.Fatalf("expected bounds %v, got %v", transparent.Bounds(), result.Bounds())
	}
	for i := range transparent.Pix {
		if result.Pix[i] != transparent.Pix[i] {
			t.Fatalf("fully transparent source should be returned unchanged, difference at byte %d", i)
		}
	}
}

// ----------------------------------- acceptance test -----------------------------------

func Test_Acceptance_TransferRGBA(t *testing.T) {
	source, err := imgio.ImreadRGBA("../res/girl.jpg")
	if err != nil {
		t.Fatalf("could not read source image: %v", err)
	}
	// Build a warm tinted reference from the source to emulate a second texture of the same scene.
	reference := image.NewRGBA(source.Rect)
	bounds := source.Bounds()
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			pixel := source.RGBAAt(x, y)
			reference.SetRGBA(x, y, color.RGBA{
				R: clampByte(int(pixel.R) + 40),
				G: clampByte(int(pixel.G) + 10),
				B: clampByte(int(pixel.B) - 30),
				A: pixel.A,
			})
		}
	}

	result, err := TransferRGBA(source, reference, 1.0)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !result.Bounds().Eq(source.Bounds()) {
		t.Fatalf("expected bounds %v, got %v", source.Bounds(), result.Bounds())
	}

	outputDir := "../res/colortransfer"
	if err := os.MkdirAll(outputDir, 0755); err != nil {
		t.Fatalf("could not create output directory: %v", err)
	}
	if err := imgio.Imwrite(reference, outputDir+"/reference.png"); err != nil {
		t.Errorf("could not write reference image: %v", err)
	}
	if err := imgio.Imwrite(result, outputDir+"/result.png"); err != nil {
		t.Errorf("could not write result image: %v", err)
	}
}

func clampByte(value int) uint8 {
	if value < 0 {
		return 0
	}
	if value > 255 {
		return 255
	}
	return uint8(value)
}
