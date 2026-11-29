package seamcarving

import (
	"image"
	"image/color"
	"testing"
)

// -------------------------------------------------------------------------------------------------------
// White box tests for the incremental energy recomputation
// -------------------------------------------------------------------------------------------------------

// noisyGray builds a deterministic, textured gray image so the energy map has many distinct
// values and ties are unlikely.
func noisyGray(w, h int) *image.Gray {
	img := image.NewGray(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := uint8((x*37 + y*91 + x*y*13) % 256)
			img.SetGray(x, y, color.Gray{Y: v})
		}
	}
	return img
}

// After removing a seam the incrementally maintained energy map must be identical to a full
// recomputation from the compacted pixels. This pins down the "recompute the affected region"
// requirement: the fast update is not merely close, it is exact.
func Test_RemoveSeam_EnergyMatchesFullRecompute(t *testing.T) {
	const (
		w = 13
		h = 9
	)
	c := buildGray(noisyGray(w, h), nil)
	energy := fullEnergy(c.pix, c.w, c.h, c.lum)

	for step := 0; step < w-1; step++ {
		cost, parent := computeCosts(energy, c.prot, c.w, c.h)
		seam := findSeam(cost, parent, c.w, c.h)
		energy = removeSeam(c, energy, seam)

		full := fullEnergy(c.pix, c.w, c.h, c.lum)
		if len(full) != len(energy) {
			t.Fatalf("step %d: energy length mismatch %d vs %d", step, len(full), len(energy))
		}
		for i := range full {
			if full[i] != energy[i] {
				t.Fatalf("step %d: energy mismatch at index %d (x=%d, y=%d): incremental %d, full %d",
					step, i, i%c.w, i/c.w, energy[i], full[i])
			}
		}
	}
}

// The same equivalence must hold when the mask is in play, because the affected region is
// chosen from the seam path only.
func Test_RemoveSeam_EnergyMatchesFullRecomputeMasked(t *testing.T) {
	const (
		w = 15
		h = 8
	)
	img := noisyGray(w, h)
	mask := NewMask(img.Bounds())
	for y := 2; y < 6; y++ {
		for x := 6; x < 11; x++ {
			SetProtected(mask, x, y, true)
		}
	}
	c := buildGray(img, mask)
	energy := fullEnergy(c.pix, c.w, c.h, c.lum)

	for step := 0; step < 5; step++ {
		cost, parent := computeCosts(energy, c.prot, c.w, c.h)
		seam := findSeam(cost, parent, c.w, c.h)
		energy = removeSeam(c, energy, seam)

		full := fullEnergy(c.pix, c.w, c.h, c.lum)
		for i := range full {
			if full[i] != energy[i] {
				t.Fatalf("step %d: energy mismatch at index %d (x=%d, y=%d): incremental %d, full %d",
					step, i, i%c.w, i/c.w, energy[i], full[i])
			}
		}
	}
}

// removing a seam must preserve every pixel which the seam does not cover, in order.
func Test_RemoveSeam_PreservesNonSeamPixels(t *testing.T) {
	const (
		w = 11
		h = 7
	)
	c := buildGray(noisyGray(w, h), nil)
	original := append([]uint32(nil), c.pix...)
	energy := fullEnergy(c.pix, c.w, c.h, c.lum)
	cost, parent := computeCosts(energy, c.prot, c.w, c.h)
	seam := findSeam(cost, parent, c.w, c.h)
	removeSeam(c, energy, seam)

	for y := 0; y < h; y++ {
		for x := 0; x < w-1; x++ {
			oldX := x
			if x >= seam[y] {
				oldX = x + 1
			}
			if c.pix[y*(w-1)+x] != original[y*w+oldX] {
				t.Fatalf("row %d column %d does not match original column %d", y, x, oldX)
			}
		}
	}
}

// The horizontal path is a transpose of the vertical one: carving the transposed image must
// equal the transpose of carving the original image.
func Test_CarveHorizontal_EqualsTransposeOfVertical(t *testing.T) {
	const (
		w = 12
		h = 16
		n = 4
	)
	img := noisyGray(w, h)

	tPix, tProt, tW, tH := transpose2(buildGray(img, nil).pix, make([]bool, w*h), w, h)
	tOriginal := newContent(tPix, tProt, tW, tH, grayLuminance)
	tOriginal.carveVertical(n)
	tPixResult := append([]uint32(nil), tOriginal.pix...)

	direct := buildGray(img, nil)
	direct.carveHorizontal(n)
	directPix := direct.pix

	// directPix is (w-? , h-n). Its transpose must equal tPixResult ordered as (h-n, w).
	if len(directPix) != len(tPixResult) {
		t.Fatalf("length mismatch: %d vs %d", len(directPix), len(tPixResult))
	}
	for y := 0; y < direct.h; y++ {
		for x := 0; x < direct.w; x++ {
			// direct.transpose() at [x, y] corresponds to tPixResult[y, x].
			if directPix[y*direct.w+x] != tPixResult[x*direct.h+y] {
				t.Fatalf("mismatch at (%d, %d)", x, y)
			}
		}
	}
}

// transpose2 is the test side helper matching content.transpose.
func transpose2(pix []uint32, prot []bool, w, h int) ([]uint32, []bool, int, int) {
	tPix := make([]uint32, w*h)
	tProt := make([]bool, w*h)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			tPix[x*h+y] = pix[y*w+x]
			tProt[x*h+y] = prot[y*w+x]
		}
	}
	return tPix, tProt, h, w
}

// A seam is connected: it changes column by at most one from row to row.
func Test_FindSeam_IsConnected(t *testing.T) {
	img := noisyGray(17, 11)
	c := buildGray(img, nil)
	pix, prot, w, h := c.pix, c.prot, c.w, c.h
	energy := fullEnergy(pix, w, h, grayLuminance)
	cost, parent := computeCosts(energy, prot, w, h)
	seam := findSeam(cost, parent, w, h)

	if len(seam) != h {
		t.Fatalf("expected %d seam points, got %d", h, len(seam))
	}
	for y := 1; y < h; y++ {
		d := seam[y] - seam[y-1]
		if d < -1 || d > 1 {
			t.Fatalf("seam is disconnected at row %d: %d -> %d", y, seam[y-1], seam[y])
		}
	}
}

// The chosen seam must be the lowest cost path, not just any connected path.
func Test_FindSeam_IsMinimalPath(t *testing.T) {
	img := noisyGray(13, 9)
	c := buildGray(img, nil)
	pix, prot, w, h := c.pix, c.prot, c.w, c.h
	energy := fullEnergy(pix, w, h, grayLuminance)
	cost, parent := computeCosts(energy, prot, w, h)
	seam := findSeam(cost, parent, w, h)

	// Adding up each pixel's own accumulated cost minus the predecessor's gives the seam path
	// cost; the last row's accumulated cost is exactly that value.
	var pathCost int64
	for y := 0; y < h; y++ {
		idx := y*w + seam[y]
		own := int64(energy[idx])
		pathCost += own
	}
	if pathCost != cost[(h-1)*w+seam[h-1]] {
		t.Fatalf("seam cost %d does not match accumulated cost %d", pathCost, cost[(h-1)*w+seam[h-1]])
	}
	// No other path can be cheaper: compare against the minimum of the bottom row.
	minBottom := cost[(h-1)*w]
	for x := 1; x < w; x++ {
		if c := cost[(h-1)*w+x]; c < minBottom {
			minBottom = c
		}
	}
	if pathCost != minBottom {
		t.Fatalf("seam cost %d is not the minimum %d", pathCost, minBottom)
	}
}

// A tie must resolve the same way every time: rebuild the same grid twice and compare the
// selected seam.
func Test_FindSeam_TieBreakDeterministic(t *testing.T) {
	// Every pixel has the same energy, so every path has the same cost. The fixed tie-break
	// must always pick the straight predecessor and, at the bottom, the leftmost column.
	const (
		w = 9
		h = 6
	)
	pix := make([]uint32, w*h)
	for i := range pix {
		pix[i] = 120
	}
	prot := make([]bool, w*h)
	energy := fullEnergy(pix, w, h, grayLuminance)
	cost, parent := computeCosts(energy, prot, w, h)
	seam := findSeam(cost, parent, w, h)
	for y := 0; y < h; y++ {
		if seam[y] != 0 {
			t.Fatalf("expected the deterministic seam to stay in column 0, row %d has column %d", y, seam[y])
		}
	}
}
