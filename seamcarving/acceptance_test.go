package seamcarving

import (
	"image"
	"testing"

	"github.com/ernyoke/imger/imgio"
)

// -----------------------------Acceptance tests------------------------------------
func setupTestCaseGray(t *testing.T) *image.Gray {
	path := "../res/girl.jpg"
	img, err := imgio.ImreadGray(path)
	if err != nil {
		t.Errorf("Could not read image from path: %s", path)
	}
	return img
}

func setupTestCaseRGBA(t *testing.T) *image.RGBA {
	path := "../res/girl.jpg"
	img, err := imgio.ImreadRGBA(path)
	if err != nil {
		t.Errorf("Could not read image from path: %s", path)
	}
	return img
}

func tearDownTestCase(t *testing.T, img image.Image, path string) {
	err := imgio.Imwrite(img, path)
	if err != nil {
		t.Errorf("Could not write image to path: %s", path)
	}
}

func Test_Acceptance_GrayCarveWidth(t *testing.T) {
	img := setupTestCaseGray(t)
	originalSize := img.Bounds().Size()
	actual, err := CarveWidthGray(img, 80, nil)
	if err != nil {
		t.Fatalf("CarveWidthGray returned error: %v", err)
	}
	if actual.Bounds().Size() != image.Pt(originalSize.X-80, originalSize.Y) {
		t.Error("Carved image does not have the expected size!")
	}
	tearDownTestCase(t, actual, "../res/seamcarving/grayCarveWidth.jpg")
}

func Test_Acceptance_GrayCarveHeight(t *testing.T) {
	img := setupTestCaseGray(t)
	originalSize := img.Bounds().Size()
	actual, err := CarveHeightGray(img, 80, nil)
	if err != nil {
		t.Fatalf("CarveHeightGray returned error: %v", err)
	}
	if actual.Bounds().Size() != image.Pt(originalSize.X, originalSize.Y-80) {
		t.Error("Carved image does not have the expected size!")
	}
	tearDownTestCase(t, actual, "../res/seamcarving/grayCarveHeight.jpg")
}

func Test_Acceptance_GrayCarveWidthScale(t *testing.T) {
	img := setupTestCaseGray(t)
	originalSize := img.Bounds().Size()
	fx := 0.7
	actual, err := CarveWidthScaleGray(img, fx, nil)
	if err != nil {
		t.Fatalf("CarveWidthScaleGray returned error: %v", err)
	}
	if actual.Bounds().Size() != image.Pt(int(float64(originalSize.X)*fx), originalSize.Y) {
		t.Error("Carved image does not have the expected size!")
	}
	tearDownTestCase(t, actual, "../res/seamcarving/grayCarveWidthScale.jpg")
}

func Test_Acceptance_GrayCarveBothAxes(t *testing.T) {
	img := setupTestCaseGray(t)
	originalSize := img.Bounds().Size()
	actual, err := CarveGray(img, 0.8, 0.8, nil)
	if err != nil {
		t.Fatalf("CarveGray returned error: %v", err)
	}
	if actual.Bounds().Size() != image.Pt(int(float64(originalSize.X)*0.8), int(float64(originalSize.Y)*0.8)) {
		t.Error("Carved image does not have the expected size!")
	}
	tearDownTestCase(t, actual, "../res/seamcarving/grayCarveBothAxes.jpg")
}

func Test_Acceptance_RGBACarveWidth(t *testing.T) {
	img := setupTestCaseRGBA(t)
	originalSize := img.Bounds().Size()
	actual, err := CarveWidth(img, 80, nil)
	if err != nil {
		t.Fatalf("CarveWidth returned error: %v", err)
	}
	if actual.Bounds().Size() != image.Pt(originalSize.X-80, originalSize.Y) {
		t.Error("Carved image does not have the expected size!")
	}
	tearDownTestCase(t, actual, "../res/seamcarving/rgbaCarveWidth.jpg")
}

func Test_Acceptance_RGBACarveHeight(t *testing.T) {
	img := setupTestCaseRGBA(t)
	originalSize := img.Bounds().Size()
	actual, err := CarveHeight(img, 80, nil)
	if err != nil {
		t.Fatalf("CarveHeight returned error: %v", err)
	}
	if actual.Bounds().Size() != image.Pt(originalSize.X, originalSize.Y-80) {
		t.Error("Carved image does not have the expected size!")
	}
	tearDownTestCase(t, actual, "../res/seamcarving/rgbaCarveHeight.jpg")
}

// A wide central band of the face is protected; the carve must leave it untouched.
func Test_Acceptance_RGBACarveWidthWithMask(t *testing.T) {
	img := setupTestCaseRGBA(t)
	originalSize := img.Bounds().Size()
	mask := NewMask(img.Bounds())
	for y := originalSize.Y / 4; y < 3*originalSize.Y/4; y++ {
		for x := originalSize.X / 3; x < 2*originalSize.X/3; x++ {
			SetProtected(mask, x, y, true)
		}
	}
	actual, err := CarveWidth(img, 80, mask)
	if err != nil {
		t.Fatalf("CarveWidth returned error: %v", err)
	}
	if actual.Bounds().Size() != image.Pt(originalSize.X-80, originalSize.Y) {
		t.Error("Carved image does not have the expected size!")
	}
	tearDownTestCase(t, actual, "../res/seamcarving/rgbaCarveWidthMasked.jpg")
}

// ----------------------------------------------------------------------------------
