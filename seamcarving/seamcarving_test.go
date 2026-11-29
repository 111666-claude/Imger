package seamcarving

import (
	"image"
	"image/color"
	"math"
	"testing"
)

// -------------------------------------------------------------------------------------------------------
// Test helpers
// -------------------------------------------------------------------------------------------------------

// verticalLineImage builds a w x h gray image filled with background colour and draws a single
// vertical line of the given colour at column lineX. The line is the "subject" which must survive
// seam carving.
func verticalLineImage(w, h, lineX int, background, line uint8) *image.Gray {
	img := image.NewGray(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.SetGray(x, y, color.Gray{Y: background})
		}
	}
	for y := 0; y < h; y++ {
		img.SetGray(lineX, y, color.Gray{Y: line})
	}
	return img
}

// horizontalLineImage builds a w x h gray image with a single horizontal line of the given
// colour at row lineY.
func horizontalLineImage(w, h, lineY int, background, line uint8) *image.Gray {
	img := image.NewGray(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.SetGray(x, y, color.Gray{Y: background})
		}
	}
	for x := 0; x < w; x++ {
		img.SetGray(x, lineY, color.Gray{Y: line})
	}
	return img
}

// countDark returns the number of pixels with value below threshold.
func countDark(img *image.Gray, threshold uint8) int {
	bounds := img.Bounds()
	count := 0
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			if img.GrayAt(x, y).Y < threshold {
				count++
			}
		}
	}
	return count
}

// countVerticalRuns counts the columns of a gray image which contain at least one dark pixel.
func countVerticalRuns(img *image.Gray, threshold uint8) int {
	bounds := img.Bounds()
	count := 0
	for x := bounds.Min.X; x < bounds.Max.X; x++ {
		hasDark := false
		for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
			if img.GrayAt(x, y).Y < threshold {
				hasDark = true
				break
			}
		}
		if hasDark {
			count++
		}
	}
	return count
}

// countHorizontalRuns counts the rows of a gray image which contain at least one dark pixel.
func countHorizontalRuns(img *image.Gray, threshold uint8) int {
	bounds := img.Bounds()
	count := 0
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		hasDark := false
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			if img.GrayAt(x, y).Y < threshold {
				hasDark = true
				break
			}
		}
		if hasDark {
			count++
		}
	}
	return count
}

// darkColumn returns the column index of the single dark vertical line, or -1 if there is not
// exactly one dark column.
func darkColumn(img *image.Gray, threshold uint8) int {
	bounds := img.Bounds()
	col := -1
	for x := bounds.Min.X; x < bounds.Max.X; x++ {
		hasDark := false
		for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
			if img.GrayAt(x, y).Y < threshold {
				hasDark = true
				break
			}
		}
		if hasDark {
			if col != -1 {
				return -1
			}
			col = x
		}
	}
	return col
}

// darkRow returns the row index of the single dark horizontal line, or -1.
func darkRow(img *image.Gray, threshold uint8) int {
	bounds := img.Bounds()
	row := -1
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		hasDark := false
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			if img.GrayAt(x, y).Y < threshold {
				hasDark = true
				break
			}
		}
		if hasDark {
			if row != -1 {
				return -1
			}
			row = y
		}
	}
	return row
}

// sameGray reports whether both images have identical bounds and pixel values.
func sameGray(t *testing.T, expected, actual *image.Gray) {
	t.Helper()
	if !expected.Bounds().Eq(actual.Bounds()) {
		t.Fatalf("bounds mismatch: expected %v, got %v", expected.Bounds(), actual.Bounds())
	}
	bounds := expected.Bounds()
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			if expected.GrayAt(x, y).Y != actual.GrayAt(x, y).Y {
				t.Fatalf("pixel mismatch at (%d, %d): expected %d, got %d",
					x, y, expected.GrayAt(x, y).Y, actual.GrayAt(x, y).Y)
			}
		}
	}
}

// rgbaFromGray widens a gray image into an opaque RGBA image.
func rgbaFromGray(gray *image.Gray) *image.RGBA {
	bounds := gray.Bounds()
	img := image.NewRGBA(bounds)
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			v := gray.GrayAt(x, y).Y
			img.SetRGBA(x, y, color.RGBA{R: v, G: v, B: v, A: 0xff})
		}
	}
	return img
}

// -------------------------------------------------------------------------------------------------------
// The fixed small image with one high contrast vertical line
// -------------------------------------------------------------------------------------------------------

const (
	lineBackground uint8 = 235
	lineForeground uint8 = 20
	lineThreshold  uint8 = 128
)

// A fixed 31 x 9 image with one vertical high contrast line at column 15. Narrowing it by five
// columns must keep the line intact (still exactly one dark column, still dark in every row)
// while the output is 26 x 9, the input stays pristine and the same input gives the same output
// twice.
func Test_CarveWidth_KeepsHighContrastVerticalLine(t *testing.T) {
	const (
		w     = 31
		h     = 9
		lineX = 15
		count = 5
	)
	original := verticalLineImage(w, h, lineX, lineBackground, lineForeground)
	originalCopy := verticalLineImage(w, h, lineX, lineBackground, lineForeground)

	actual, err := CarveWidthGray(original, count, nil)
	if err != nil {
		t.Fatalf("CarveWidthGray returned error: %v", err)
	}

	// The output dimensions are exact.
	expectedSize := image.Pt(w-count, h)
	if actual.Bounds() != image.Rect(0, 0, expectedSize.X, expectedSize.Y) {
		t.Fatalf("expected bounds %v, got %v", image.Rect(0, 0, expectedSize.X, expectedSize.Y), actual.Bounds())
	}

	// Exactly one dark column survives.
	if col := darkColumn(actual, lineThreshold); col == -1 {
		t.Fatalf("expected exactly one dark column, found none")
	} else if countVerticalRuns(actual, lineThreshold) != 1 {
		t.Fatalf("expected exactly one dark column, found %d", countVerticalRuns(actual, lineThreshold))
	}

	// The line stays vertical and continuous: every row still contains exactly one dark
	// pixel, and their columns are the same column (a straight line, not a slanted or broken
	// seam path).
	lineCol := -1
	for y := 0; y < expectedSize.Y; y++ {
		dark := -1
		for x := 0; x < expectedSize.X; x++ {
			if actual.GrayAt(x, y).Y < lineThreshold {
				if dark != -1 {
					t.Fatalf("row %d has more than one dark pixel", y)
				}
				dark = x
			}
		}
		if dark == -1 {
			t.Fatalf("row %d lost the line", y)
		}
		if lineCol == -1 {
			lineCol = dark
		} else if dark != lineCol {
			t.Fatalf("line is not vertical: row %d has dark pixel at %d, previous rows at %d", y, dark, lineCol)
		}
	}
	// The line was at column 15; five columns to its right were removed, so it moved left.
	if want := lineX - count; lineCol != want {
		t.Fatalf("expected surviving line at column %d, got %d", want, lineCol)
	}

	// The original image must not have been touched.
	sameGray(t, originalCopy, original)

	// Determinism: the same call twice gives identical pixels.
	again, err := CarveWidthGray(original, count, nil)
	if err != nil {
		t.Fatalf("second CarveWidthGray returned error: %v", err)
	}
	sameGray(t, actual, again)
}

// The same fixed image carved by a scale factor must behave like the count based call for the
// derived count.
func Test_CarveWidthScale_KeepsHighContrastVerticalLine(t *testing.T) {
	const (
		w     = 31
		h     = 9
		lineX = 15
	)
	original := verticalLineImage(w, h, lineX, lineBackground, lineForeground)

	// int(31 * 0.8) == 24, so eight seams are removed, the same count the count API uses.
	fx := 0.8
	target := int(float64(w) * fx)
	scaleResult, err := CarveWidthScaleGray(original, fx, nil)
	if err != nil {
		t.Fatalf("CarveWidthScaleGray returned error: %v", err)
	}
	countResult, err := CarveWidthGray(original, w-target, nil)
	if err != nil {
		t.Fatalf("CarveWidthGray returned error: %v", err)
	}
	if scaleResult.Bounds().Size().X != target {
		t.Fatalf("expected width %d, got %d", target, scaleResult.Bounds().Size().X)
	}
	sameGray(t, countResult, scaleResult)
	if col := darkColumn(scaleResult, lineThreshold); col != lineX-(w-target) {
		t.Fatalf("expected line at column %d, got %d", lineX-(w-target), col)
	}
}

// Shortening the same fixed image must keep a horizontal high contrast line and reach the
// requested height.
func Test_CarveHeight_KeepsHighContrastHorizontalLine(t *testing.T) {
	const (
		w     = 9
		h     = 31
		lineY = 15
		count = 5
	)
	original := horizontalLineImage(w, h, lineY, lineBackground, lineForeground)
	actual, err := CarveHeightGray(original, count, nil)
	if err != nil {
		t.Fatalf("CarveHeightGray returned error: %v", err)
	}
	if actual.Bounds().Size() != image.Pt(w, h-count) {
		t.Fatalf("expected size %v, got %v", image.Pt(w, h-count), actual.Bounds().Size())
	}
	if darkRow(actual, lineThreshold) != lineY-count {
		t.Fatalf("expected surviving line at row %d, got %d", lineY-count, darkRow(actual, lineThreshold))
	}
	for y := 0; y < h-count; y++ {
		dark := 0
		for x := 0; x < w; x++ {
			if actual.GrayAt(x, y).Y < lineThreshold {
				dark++
			}
		}
		if y == lineY-count && dark != w {
			t.Fatalf("horizontal line row %d is not continuous: %d dark pixels", y, dark)
		}
	}
}

// A high contrast subject must survive even when the protection mask is absent: the energy of
// the line is much higher than the flat background, so only background seams are removed.
func Test_CarveWidth_FlatBackgroundRemovedFirst(t *testing.T) {
	const (
		w     = 21
		h     = 7
		lineX = 10
		count = 8
	)
	original := verticalLineImage(w, h, lineX, lineBackground, lineForeground)
	actual, err := CarveWidthGray(original, count, nil)
	if err != nil {
		t.Fatalf("CarveWidthGray returned error: %v", err)
	}
	if darkC := countDark(actual, lineThreshold); darkC != h {
		t.Fatalf("expected %d dark line pixels, got %d", h, darkC)
	}
	if col := darkColumn(actual, lineThreshold); col < 0 {
		t.Fatal("the vertical line did not survive")
	}
}

// -------------------------------------------------------------------------------------------------------
// Protection mask
// -------------------------------------------------------------------------------------------------------

// A mask which covers the low-energy subject keeps it from being carved even though the
// subject has a lower energy than its surroundings. Here the subject is actually the darker,
// flat left half which the energy heuristic alone would delete.
func Test_CarveWidth_ProtectionMaskKeepsSubject(t *testing.T) {
	const (
		w       = 30
		h       = 10
		subject = 12 // right edge of the protected flat left part
		count   = 5
	)
	// The left part is flat (low energy) and the right part has texture (high energy).
	original := image.NewGray(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if x <= subject {
				original.SetGray(x, y, color.Gray{Y: 100})
			} else {
				// A checkerboard gives a high gradient energy everywhere on the right.
				if (x+y)%2 == 0 {
					original.SetGray(x, y, color.Gray{Y: 0})
				} else {
					original.SetGray(x, y, color.Gray{Y: 255})
				}
			}
		}
	}

	mask := NewMask(original.Bounds())
	for y := 0; y < h; y++ {
		for x := 0; x <= subject; x++ {
			SetProtected(mask, x, y, true)
		}
	}

	actual, err := CarveWidthGray(original, count, mask)
	if err != nil {
		t.Fatalf("CarveWidthGray returned error: %v", err)
	}
	if actual.Bounds().Size() != image.Pt(w-count, h) {
		t.Fatalf("expected size %v, got %v", image.Pt(w-count, h), actual.Bounds().Size())
	}
	// Every pixel of the protected left part is still flat at 100: no seam crossed it.
	for y := 0; y < h; y++ {
		for x := 0; x <= subject; x++ {
			if actual.GrayAt(x, y).Y != 100 {
				t.Fatalf("protected pixel (%d, %d) changed to %d", x, y, actual.GrayAt(x, y).Y)
			}
		}
	}
	// Without the mask the flat, low energy part is carved away: only 8 of its 13 columns
	// remain, whereas the protected result keeps all 13.
	unprotected, err := CarveWidthGray(original, count, nil)
	if err != nil {
		t.Fatalf("CarveWidthGray without mask returned error: %v", err)
	}
	if kept := flatColumns(unprotected); kept >= subject+1 {
		t.Fatalf("expected the unprotected carve to remove flat columns, kept %d", kept)
	}
	if sameGrayEqual(unprotected, actual) {
		t.Fatal("expected the mask to change the carve result")
	}
}

// flatColumns counts the columns whose top pixel is the flat value 100.
func flatColumns(img *image.Gray) int {
	count := 0
	for x := 0; x < img.Bounds().Dx(); x++ {
		if img.GrayAt(x, 0).Y == 100 {
			count++
		}
	}
	return count
}

// sameGrayEqual reports whether both images have the same size and identical pixels.
func sameGrayEqual(a, b *image.Gray) bool {
	if !a.Bounds().Size().Eq(b.Bounds().Size()) {
		return false
	}
	for y := 0; y < a.Bounds().Dy(); y++ {
		for x := 0; x < a.Bounds().Dx(); x++ {
			if a.GrayAt(x, y).Y != b.GrayAt(x, y).Y {
				return false
			}
		}
	}
	return true
}

// Protection must work for horizontal carving as well.
func Test_CarveHeight_ProtectionMaskKeepsSubject(t *testing.T) {
	const (
		w       = 10
		h       = 30
		subject = 12
		count   = 5
	)
	original := image.NewGray(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if y <= subject {
				original.SetGray(x, y, color.Gray{Y: 100})
			} else if (x+y)%2 == 0 {
				original.SetGray(x, y, color.Gray{Y: 0})
			} else {
				original.SetGray(x, y, color.Gray{Y: 255})
			}
		}
	}
	mask := NewMask(original.Bounds())
	for y := 0; y <= subject; y++ {
		for x := 0; x < w; x++ {
			SetProtected(mask, x, y, true)
		}
	}
	actual, err := CarveHeightGray(original, count, mask)
	if err != nil {
		t.Fatalf("CarveHeightGray returned error: %v", err)
	}
	if actual.Bounds().Size() != image.Pt(w, h-count) {
		t.Fatalf("expected size %v, got %v", image.Pt(w, h-count), actual.Bounds().Size())
	}
	for y := 0; y <= subject; y++ {
		for x := 0; x < w; x++ {
			if actual.GrayAt(x, y).Y != 100 {
				t.Fatalf("protected pixel (%d, %d) changed to %d", x, y, actual.GrayAt(x, y).Y)
			}
		}
	}
}

// A mask which protects every pixel must still produce a well defined result instead of
// looping or failing: seams are selected by ordinary energy and at least the requested size
// is reached.
func Test_CarveWidth_FullyProtectedIsWellDefined(t *testing.T) {
	const (
		w     = 12
		h     = 6
		count = 3
	)
	original := verticalLineImage(w, h, 5, lineBackground, lineForeground)
	mask := NewMask(original.Bounds())
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			SetProtected(mask, x, y, true)
		}
	}
	actual, err := CarveWidthGray(original, count, mask)
	if err != nil {
		t.Fatalf("CarveWidthGray returned error: %v", err)
	}
	if actual.Bounds().Size() != image.Pt(w-count, h) {
		t.Fatalf("expected size %v, got %v", image.Pt(w-count, h), actual.Bounds().Size())
	}
	if darkColumn(actual, lineThreshold) < 0 {
		t.Fatal("expected the high contrast line to survive the fully protected carve")
	}
}

// A mask with a different origin but the same size is rejected with a distinct error.
func Test_MaskBoundsMismatch(t *testing.T) {
	original := verticalLineImage(9, 4, 4, lineBackground, lineForeground)
	mask := NewMask(image.Rect(3, 3, 12, 7))
	_, err := CarveWidthGray(original, 2, mask)
	if err != ErrMaskBoundsMismatch {
		t.Fatalf("expected ErrMaskBoundsMismatch, got %v", err)
	}
}

// A mask with a different size is rejected.
func Test_MaskSizeMismatch(t *testing.T) {
	original := verticalLineImage(9, 4, 4, lineBackground, lineForeground)
	mask := NewMask(image.Rect(0, 0, 8, 4))
	_, err := CarveWidthGray(original, 2, mask)
	if err != ErrMaskSizeMismatch {
		t.Fatalf("expected ErrMaskSizeMismatch, got %v", err)
	}
	// The combined carve validates the mask too, instead of silently ignoring it.
	if _, err := CarveGray(original, 0.8, 0.8, mask); err != ErrMaskSizeMismatch {
		t.Fatalf("CarveGray: expected ErrMaskSizeMismatch, got %v", err)
	}
}

// -------------------------------------------------------------------------------------------------------
// Invalid input and immutability
// -------------------------------------------------------------------------------------------------------

// Invalid seam counts must return ErrInvalidSize and must not touch the input.
func Test_InvalidCounts(t *testing.T) {
	original := verticalLineImage(5, 3, 2, lineBackground, lineForeground)
	copyOriginal := verticalLineImage(5, 3, 2, lineBackground, lineForeground)
	for _, count := range []int{-1, 5, 99} {
		if _, err := CarveWidthGray(original, count, nil); err != ErrInvalidSize {
			t.Fatalf("CarveWidthGray count %d: expected ErrInvalidSize, got %v", count, err)
		}
		if _, err := CarveHeightGray(original, count, nil); err != ErrInvalidSize {
			t.Fatalf("CarveHeightGray count %d: expected ErrInvalidSize, got %v", count, err)
		}
	}
	sameGray(t, copyOriginal, original)
}

// A zero count returns an unchanged copy with the original bounds and not the same pointer.
func Test_ZeroCountReturnsCopy(t *testing.T) {
	original := verticalLineImage(5, 3, 2, lineBackground, lineForeground)
	copyOriginal := verticalLineImage(5, 3, 2, lineBackground, lineForeground)
	actual, err := CarveWidthGray(original, 0, nil)
	if err != nil {
		t.Fatalf("CarveWidthGray returned error: %v", err)
	}
	sameGray(t, copyOriginal, actual)
	if actual == original {
		t.Fatal("expected an independent copy, got the same image pointer")
	}
	// Mutating the result must not change the input.
	actual.SetGray(0, 0, color.Gray{Y: 0})
	if original.GrayAt(0, 0).Y == 0 {
		t.Fatal("input was modified through the returned copy")
	}
}

// Non zero bounds: the output starts at (0, 0) and only the pixels of the input bounds are
// read, so the surrounding "outside" pixels never leak into the result.
func Test_NonZeroBounds(t *testing.T) {
	const (
		w     = 21
		h     = 9
		lineX = 10
		count = 4
	)
	// The visible window is a sub image of a larger, differently filled canvas. SubImage keeps
	// the parent coordinates, so the origin is non zero.
	canvas := image.NewGray(image.Rect(0, 0, w+30, h+30))
	for y := 0; y < h+30; y++ {
		for x := 0; x < w+30; x++ {
			canvas.SetGray(x, y, color.Gray{Y: 250})
		}
	}
	window := image.Rect(10, 10, 10+w, 10+h)
	sub := canvas.SubImage(window).(*image.Gray)
	for y := window.Min.Y; y < window.Max.Y; y++ {
		for x := window.Min.X; x < window.Max.X; x++ {
			sub.SetGray(x, y, color.Gray{Y: lineBackground})
		}
	}
	for y := window.Min.Y; y < window.Max.Y; y++ {
		sub.SetGray(lineX+window.Min.X, y, color.Gray{Y: lineForeground})
	}

	expectedRef := verticalLineImage(w, h, lineX, lineBackground, lineForeground)
	expected, err := CarveWidthGray(expectedRef, count, nil)
	if err != nil {
		t.Fatalf("CarveWidthGray on reference returned error: %v", err)
	}
	actual, err := CarveWidthGray(sub, count, nil)
	if err != nil {
		t.Fatalf("CarveWidthGray on sub image returned error: %v", err)
	}
	if actual.Bounds() != image.Rect(0, 0, w-count, h) {
		t.Fatalf("expected bounds %v, got %v", image.Rect(0, 0, w-count, h), actual.Bounds())
	}
	sameGray(t, expected, actual)
}

// A sub image mask with the same bounds as the sub image is accepted; a full sized mask is
// rejected because the bounds differ.
func Test_NonZeroBoundsMask(t *testing.T) {
	const (
		w     = 21
		h     = 9
		lineX = 10
		count = 4
	)
	canvas := image.NewGray(image.Rect(0, 0, w+20, h+20))
	window := image.Rect(5, 5, 5+w, 5+h)
	sub := canvas.SubImage(window).(*image.Gray)
	for y := window.Min.Y; y < window.Max.Y; y++ {
		for x := window.Min.X; x < window.Max.X; x++ {
			sub.SetGray(x, y, color.Gray{Y: lineBackground})
		}
	}
	for y := window.Min.Y; y < window.Max.Y; y++ {
		sub.SetGray(lineX+window.Min.X, y, color.Gray{Y: lineForeground})
	}
	mask := NewMask(window)
	for y := window.Min.Y; y < window.Max.Y; y++ {
		SetProtected(mask, lineX+window.Min.X, y, true)
	}
	actual, err := CarveWidthGray(sub, count, mask)
	if err != nil {
		t.Fatalf("CarveWidthGray returned error: %v", err)
	}
	if actual.Bounds().Size() != image.Pt(w-count, h) {
		t.Fatalf("expected size %v, got %v", image.Pt(w-count, h), actual.Bounds().Size())
	}
	if darkColumn(actual, lineThreshold) < 0 {
		t.Fatal("the protected line did not survive")
	}
}

// Seam carving must keep at least one pixel along the carved axis and terminate cleanly.
func Test_CarveToSinglePixel(t *testing.T) {
	original := verticalLineImage(5, 4, 2, lineBackground, lineForeground)
	actual, err := CarveWidthGray(original, 4, nil)
	if err != nil {
		t.Fatalf("CarveWidthGray returned error: %v", err)
	}
	if actual.Bounds().Size() != image.Pt(1, 4) {
		t.Fatalf("expected size 1x4, got %v", actual.Bounds().Size())
	}
	// Exactly one column remains and every row of it is uniform (it was a column of the
	// original image, so the result is a valid slice of it).
	v := actual.GrayAt(0, 0).Y
	for y := 0; y < 4; y++ {
		if actual.GrayAt(0, y).Y != v {
			t.Fatalf("surviving column is not uniform: row %d has %d, row 0 has %d", y, actual.GrayAt(0, y).Y, v)
		}
	}
}

// -------------------------------------------------------------------------------------------------------
// RGBA behaviour
// -------------------------------------------------------------------------------------------------------

// On RGBA images the transparent pixels must be removed before the opaque content, and alpha
// values must be preserved byte for byte for the surviving pixels.
func Test_CarveWidthRGBA_TransparentPixelsRemovedFirst(t *testing.T) {
	const (
		w     = 20
		h     = 6
		count = 6
	)
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	// Opaque vertical line at column 10, everything else transparent.
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.SetRGBA(x, y, color.RGBA{})
		}
		img.SetRGBA(10, y, color.RGBA{R: 255, G: 255, B: 255, A: 255})
	}
	original := copyRGBA(img)

	actual, err := CarveWidth(img, count, nil)
	if err != nil {
		t.Fatalf("CarveWidth returned error: %v", err)
	}
	if actual.Bounds().Size() != image.Pt(w-count, h) {
		t.Fatalf("expected size %v, got %v", image.Pt(w-count, h), actual.Bounds().Size())
	}
	// The opaque line is untouched in every row, at column 10-count.
	for y := 0; y < h; y++ {
		px := actual.RGBAAt(10-count, y)
		if px.A != 255 || px.R != 255 || px.G != 255 || px.B != 255 {
			t.Fatalf("opaque line pixel changed at row %d: %v", y, px)
		}
	}
	// All other remaining pixels stay fully transparent.
	for y := 0; y < h; y++ {
		for x := 0; x < w-count; x++ {
			if x == 10-count {
				continue
			}
			if px := actual.RGBAAt(x, y); px != (color.RGBA{}) {
				t.Fatalf("expected transparent pixel at (%d, %d), got %v", x, y, px)
			}
		}
	}
	sameRGBA(t, original, img)
}

// Alphas of semi transparent pixels are copied verbatim, not transformed.
func Test_CarveWidthRGBA_PreservesAlpha(t *testing.T) {
	const (
		w     = 16
		h     = 5
		count = 3
	)
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if x == 7 {
				img.SetRGBA(x, y, color.RGBA{R: 100, G: 200, B: 50, A: 128})
			} else {
				img.SetRGBA(x, y, color.RGBA{R: 0, G: 0, B: 0, A: 255})
			}
		}
	}
	actual, err := CarveWidth(img, count, nil)
	if err != nil {
		t.Fatalf("CarveWidth returned error: %v", err)
	}
	found := false
	for y := 0; y < h; y++ {
		for x := 0; x < w-count; x++ {
			px := actual.RGBAAt(x, y)
			if px == (color.RGBA{R: 100, G: 200, B: 50, A: 128}) {
				found = true
			}
		}
	}
	if !found {
		t.Fatal("the semi transparent high contrast column did not survive unchanged")
	}
}

// The glyph image itself must stay readable: the RGBA API of the fixed line behaves like the
// gray API.
func Test_CarveWidthRGBA_KeepsLine(t *testing.T) {
	originalGray := verticalLineImage(31, 9, 15, lineBackground, lineForeground)
	originalRGBA := rgbaFromGray(originalGray)
	actual, err := CarveWidth(originalRGBA, 5, nil)
	if err != nil {
		t.Fatalf("CarveWidth returned error: %v", err)
	}
	grayActual := image.NewGray(actual.Bounds())
	for y := 0; y < actual.Bounds().Dy(); y++ {
		for x := 0; x < actual.Bounds().Dx(); x++ {
			grayActual.SetGray(x, y, color.Gray{Y: actual.RGBAAt(x, y).R})
		}
	}
	expected, err := CarveWidthGray(originalGray, 5, nil)
	if err != nil {
		t.Fatalf("CarveWidthGray returned error: %v", err)
	}
	sameGray(t, expected, grayActual)
}

// -------------------------------------------------------------------------------------------------------
// Errors of the scale factor API
// -------------------------------------------------------------------------------------------------------

func Test_ScaleFactors(t *testing.T) {
	original := verticalLineImage(10, 6, 5, lineBackground, lineForeground)
	for _, fx := range []float64{1, 1.5, 0, -0.5, math.NaN()} {
		if _, err := CarveWidthScaleGray(original, fx, nil); err != ErrCannotEnlarge {
			t.Fatalf("fx %v: expected ErrCannotEnlarge, got %v", fx, err)
		}
	}
	// A tiny factor clamps to one column instead of producing a zero width image.
	result, err := CarveWidthScaleGray(original, 0.001, nil)
	if err != nil {
		t.Fatalf("CarveWidthScaleGray returned error: %v", err)
	}
	if result.Bounds().Size() != image.Pt(1, 6) {
		t.Fatalf("expected 1x6, got %v", result.Bounds().Size())
	}
}

// The combined carve applies width then height and honours both factors.
func Test_CarveGray_BothAxes(t *testing.T) {
	original := verticalLineImage(20, 12, 10, lineBackground, lineForeground)
	actual, err := CarveGray(original, 0.7, 0.5, nil)
	if err != nil {
		t.Fatalf("CarveGray returned error: %v", err)
	}
	if actual.Bounds().Size() != image.Pt(14, 6) {
		t.Fatalf("expected 14x6, got %v", actual.Bounds().Size())
	}
	if darkColumn(actual, lineThreshold) != 4 {
		t.Fatalf("expected the line at column 4, got %d", darkColumn(actual, lineThreshold))
	}
}

// The combined carve's height stage must keep honouring the protection mask. Here the mask
// protects the bottom rows, so the height stage must not remove them.
func Test_CarveGray_ProtectionAcrossStages(t *testing.T) {
	const (
		w  = 30
		h  = 20
		fx = 0.8
		fy = 0.7
	)
	original := image.NewGray(image.Rect(0, 0, w, h))
	// The top part is textured, the bottom part is protected and flat.
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if y >= 12 {
				original.SetGray(x, y, color.Gray{Y: 60})
			} else if (x+y)%2 == 0 {
				original.SetGray(x, y, color.Gray{Y: 0})
			} else {
				original.SetGray(x, y, color.Gray{Y: 255})
			}
		}
	}
	mask := NewMask(original.Bounds())
	for y := 12; y < h; y++ {
		for x := 0; x < w; x++ {
			SetProtected(mask, x, y, true)
		}
	}
	actual, err := CarveGray(original, fx, fy, mask)
	if err != nil {
		t.Fatalf("CarveGray returned error: %v", err)
	}
	if actual.Bounds().Size() != image.Pt(int(float64(w)*fx), int(float64(h)*fy)) {
		t.Fatalf("expected 24x14, got %v", actual.Bounds().Size())
	}
	// The protected flat rows all survive: the eight protected rows occupy the bottom of the
	// result unchanged.
	rowsLeft := actual.Bounds().Dy()
	for y := rowsLeft - 8; y < rowsLeft; y++ {
		for x := 0; x < actual.Bounds().Dx(); x++ {
			if actual.GrayAt(x, y).Y != 60 {
				t.Fatalf("protected pixel (%d, %d) changed to %d", x, y, actual.GrayAt(x, y).Y)
			}
		}
	}
}

// sameRGBA compares two RGBA images with identical bounds.
func sameRGBA(t *testing.T, expected, actual *image.RGBA) {
	t.Helper()
	if !expected.Bounds().Eq(actual.Bounds()) {
		t.Fatalf("bounds mismatch: expected %v, got %v", expected.Bounds(), actual.Bounds())
	}
	bounds := expected.Bounds()
	for y := bounds.Min.Y; y < bounds.Max.Y; y++ {
		for x := bounds.Min.X; x < bounds.Max.X; x++ {
			if expected.RGBAAt(x, y) != actual.RGBAAt(x, y) {
				t.Fatalf("pixel mismatch at (%d, %d): expected %v, got %v",
					x, y, expected.RGBAAt(x, y), actual.RGBAAt(x, y))
			}
		}
	}
}
