package seamcarving

import (
	"image"
	"image/color"
)

// The heart of seam carving works on a compact pixel grid: a flat []uint32 pixel buffer
// with a row stride, a parallel protection flag per pixel and a luminance function which
// extracts a comparable scalar value out of a packed pixel. Vertical seams are removed
// directly. Horizontal seams are removed by transposing the grid, reusing the vertical
// implementation and transposing the result back, so both directions share one thoroughly
// tested code path.

// luminanceFunc extracts a scalar luminance value (0..255 scale) from a packed pixel.
type luminanceFunc func(pixel uint32) uint32

const (
	// protectedPenalty is added to the accumulated cost of every pixel covered by the
	// protection mask. It is far larger than any possible sum of image gradients, so a seam
	// which crosses a protected pixel is always more expensive than any unprotected seam
	// of the same image. If a whole row is protected every seam has to cross it and the
	// ordinary lowest energy rule decides which protected pixel is used.
	protectedPenalty int64 = 1 << 40

	// channelMask extracts one 8 bit channel of a packed pixel.
	channelMask uint32 = 0xff
)

// content is a compact, axis independent representation of the image being carved.
type content struct {
	pix  []uint32
	prot []bool
	w    int
	h    int
	lum  luminanceFunc
}

func newContent(pix []uint32, prot []bool, w, h int, lum luminanceFunc) *content {
	return &content{pix: pix, prot: prot, w: w, h: h, lum: lum}
}

func packRGBA(c color.RGBA) uint32 {
	return uint32(c.R)<<24 | uint32(c.G)<<16 | uint32(c.B)<<8 | uint32(c.A)
}

func unpackRGBA(p uint32) color.RGBA {
	return color.RGBA{
		R: uint8(p >> 24),
		G: uint8(p >> 16),
		B: uint8(p >> 8),
		A: uint8(p),
	}
}

// rgbaLuminance converts a packed RGBA pixel into a luminance value. The colour channels are
// premultiplied by alpha, so fully transparent pixels have a luminance of zero and therefore
// the lowest gradient energy: transparent areas are removed before any visible content.
func rgbaLuminance(pixel uint32) uint32 {
	a := pixel & channelMask
	r := (pixel >> 24) & channelMask
	g := (pixel >> 16) & channelMask
	b := (pixel >> 8) & channelMask
	pr := r * a / 255
	pg := g * a / 255
	pb := b * a / 255
	return (pr + pg + pb) / 3
}

// grayLuminance returns the gray value of a packed gray pixel.
func grayLuminance(pixel uint32) uint32 {
	return pixel & channelMask
}

// buildRGBA reads the RGBA image into a compact content grid. The image bounds origin is
// respected when reading, but the grid itself starts at (0, 0).
func buildRGBA(img *image.RGBA, mask *Mask) *content {
	bounds := img.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	pix := make([]uint32, w*h)
	offset := bounds.Min
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			pix[y*w+x] = packRGBA(img.RGBAAt(x+offset.X, y+offset.Y))
		}
	}
	return newContent(pix, buildProtection(bounds, mask), w, h, rgbaLuminance)
}

// buildGray reads the gray image into a compact content grid.
func buildGray(img *image.Gray, mask *Mask) *content {
	bounds := img.Bounds()
	w, h := bounds.Dx(), bounds.Dy()
	pix := make([]uint32, w*h)
	offset := bounds.Min
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			pix[y*w+x] = uint32(img.GrayAt(x+offset.X, y+offset.Y).Y)
		}
	}
	return newContent(pix, buildProtection(bounds, mask), w, h, grayLuminance)
}

// toRGBA materialises the content grid as a new RGBA image with bounds starting at (0, 0).
func (c *content) toRGBA() *image.RGBA {
	res := image.NewRGBA(image.Rect(0, 0, c.w, c.h))
	for y := 0; y < c.h; y++ {
		for x := 0; x < c.w; x++ {
			res.SetRGBA(x, y, unpackRGBA(c.pix[y*c.w+x]))
		}
	}
	return res
}

// toGray materialises the content grid as a new Gray image with bounds starting at (0, 0).
func (c *content) toGray() *image.Gray {
	res := image.NewGray(image.Rect(0, 0, c.w, c.h))
	for y := 0; y < c.h; y++ {
		for x := 0; x < c.w; x++ {
			res.SetGray(x, y, color.Gray{Y: uint8(c.pix[y*c.w+x] & channelMask)})
		}
	}
	return res
}

// buildProtection turns the optional protection mask into a per pixel boolean grid of the
// image size. A mask pixel with any non zero alpha protects its image pixel; a nil mask
// leaves every pixel unprotected.
func buildProtection(imgBounds image.Rectangle, mask *image.Alpha) []bool {
	w, h := imgBounds.Dx(), imgBounds.Dy()
	prot := make([]bool, w*h)
	if mask == nil {
		return prot
	}
	maskBounds := mask.Bounds()
	offset := imgBounds.Min
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			px, py := x+offset.X, y+offset.Y
			if image.Pt(px, py).In(maskBounds) && mask.AlphaAt(px, py).A != 0 {
				prot[y*w+x] = true
			}
		}
	}
	return prot
}

// energyAt computes the local luminance gradient energy of a single pixel as the sum of the
// absolute luminance differences to its left, right, up and down neighbours. Neighbours
// outside the image are clamped to the border pixel.
//
// Using the four differences (rather than a central difference) is deliberate: a one pixel
// thin high contrast line has identical neighbours on both sides, so a central difference of
// |I(x-1) - I(x+1)| would see no gradient at all and the line would be the first thing carved.
// The four neighbour form gives such a line the maximum energy of its row/column and keeps
// it. Flat areas still score zero.
func energyAt(pix []uint32, w, h, x, y int, lum luminanceFunc) uint32 {
	center := lum(pix[y*w+x])
	left := lum(pix[y*w+clamp(x-1, w)])
	right := lum(pix[y*w+clamp(x+1, w)])
	up := lum(pix[clamp(y-1, h)*w+x])
	down := lum(pix[clamp(y+1, h)*w+x])

	var e int64
	e += abs64(int64(center) - int64(left))
	e += abs64(int64(center) - int64(right))
	e += abs64(int64(center) - int64(up))
	e += abs64(int64(center) - int64(down))
	return uint32(e)
}

// fullEnergy computes the gradient energy of every pixel of the grid.
func fullEnergy(pix []uint32, w, h int, lum luminanceFunc) []uint32 {
	energy := make([]uint32, w*h)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			energy[y*w+x] = energyAt(pix, w, h, x, y, lum)
		}
	}
	return energy
}

// computeCosts runs the dynamic program which accumulates the smallest path cost from the
// top row to every pixel, together with the preferred predecessor of each pixel. The
// predecessor is encoded as -1 (upper left), 0 (straight up) and +1 (upper right). Ties
// prefer straight up, then upper left, then upper right; this fixed order makes the result
// deterministic.
func computeCosts(energy []uint32, prot []bool, w, h int) (cost []int64, parent []int8) {
	cost = make([]int64, w*h)
	parent = make([]int8, w*h)
	for x := 0; x < w; x++ {
		cost[x] = int64(energy[x])
		if prot[x] {
			cost[x] += protectedPenalty
		}
		parent[x] = 0
	}
	for y := 1; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := y*w + x
			prev := (y-1)*w + x
			bestCost := cost[prev]
			bestParent := int8(0)
			if x > 0 && cost[prev-1] < bestCost {
				bestCost = cost[prev-1]
				bestParent = -1
			}
			if x < w-1 && cost[prev+1] < bestCost {
				bestCost = cost[prev+1]
				bestParent = 1
			}
			own := int64(energy[idx])
			if prot[idx] {
				own += protectedPenalty
			}
			cost[idx] = own + bestCost
			parent[idx] = bestParent
		}
	}
	return cost, parent
}

// findSeam selects the lowest cost path through the cost map and returns, for every row, the
// column occupied by the seam. Bottom row ties prefer the leftmost column.
func findSeam(cost []int64, parent []int8, w, h int) []int {
	bestX := 0
	bestCost := cost[(h-1)*w]
	for x := 1; x < w; x++ {
		if c := cost[(h-1)*w+x]; c < bestCost {
			bestCost = c
			bestX = x
		}
	}
	seam := make([]int, h)
	x := bestX
	for y := h - 1; y >= 0; y-- {
		seam[y] = x
		if y > 0 {
			x += int(parent[y*w+x])
		}
	}
	return seam
}

// mapColumn returns the old column of a new column after a seam at old column seamX was
// removed from a row.
func mapColumn(x, seamX int) int {
	if x < seamX {
		return x
	}
	return x + 1
}

// removeSeam removes the given vertical seam, compacts the pixel and protection buffers and
// updates the energy buffer. Energy values are shifted and only the small neighbourhood
// around the seam (plus the seam points of the rows above and below, which can now see a
// different vertical neighbour) is recomputed; this is the "recompute the affected region"
// step. It returns the new width.
func removeSeam(c *content, energy []uint32, seam []int) []uint32 {
	w, h := c.w, c.h
	newW := w - 1
	newPix := make([]uint32, newW*h)
	newProt := make([]bool, newW*h)
	newEnergy := make([]uint32, newW*h)

	// Step one: build the compacted pixel and protection grids.
	for y := 0; y < h; y++ {
		sx := seam[y]
		oldBase := y * w
		newBase := y * newW
		copy(newPix[newBase:newBase+sx], c.pix[oldBase:oldBase+sx])
		copy(newPix[newBase+sx:newBase+newW], c.pix[oldBase+sx+1:oldBase+w])
		copy(newProt[newBase:newBase+sx], c.prot[oldBase:oldBase+sx])
		copy(newProt[newBase+sx:newBase+newW], c.prot[oldBase+sx+1:oldBase+w])
	}

	// Step two: shift the still valid energy values and recompute the affected columns.
	for y := 0; y < h; y++ {
		sx := seam[y]
		lo, hi := sx, sx
		if y > 0 {
			lo = minInt(lo, seam[y-1])
			hi = maxInt(hi, seam[y-1])
		}
		if y+1 < h {
			lo = minInt(lo, seam[y+1])
			hi = maxInt(hi, seam[y+1])
		}
		lo = clamp(lo-1, newW)
		hi = clamp(hi+1, newW)

		oldBase := y * w
		newBase := y * newW
		for x := 0; x < lo; x++ {
			newEnergy[newBase+x] = energy[oldBase+mapColumn(x, sx)]
		}
		for x := lo; x <= hi; x++ {
			newEnergy[newBase+x] = energyAt(newPix, newW, h, x, y, c.lum)
		}
		for x := hi + 1; x < newW; x++ {
			newEnergy[newBase+x] = energy[oldBase+mapColumn(x, sx)]
		}
	}

	c.pix = newPix
	c.prot = newProt
	c.w = newW
	return newEnergy
}

// carveVertical removes count vertical seams from the content grid in place.
func (c *content) carveVertical(count int) {
	if count == 0 || c.w == 0 || c.h == 0 {
		return
	}
	energy := fullEnergy(c.pix, c.w, c.h, c.lum)
	for i := 0; i < count; i++ {
		cost, parent := computeCosts(energy, c.prot, c.w, c.h)
		seam := findSeam(cost, parent, c.w, c.h)
		energy = removeSeam(c, energy, seam)
	}
}

// transpose swaps the width and the height of the content grid.
func (c *content) transpose() {
	tPix := make([]uint32, c.w*c.h)
	tProt := make([]bool, c.w*c.h)
	w, h := c.w, c.h
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			tPix[x*h+y] = c.pix[y*w+x]
			tProt[x*h+y] = c.prot[y*w+x]
		}
	}
	c.pix = tPix
	c.prot = tProt
	c.w, c.h = h, w
}

// carveHorizontal removes count horizontal seams by transposing the grid, carving vertical
// seams and transposing the result back. A horizontal seam is a connected path from the left
// column to the right column which moves by at most one row per column.
func (c *content) carveHorizontal(count int) {
	if count == 0 || c.w == 0 || c.h == 0 {
		return
	}
	c.transpose()
	c.carveVertical(count)
	c.transpose()
}

func clamp(value, size int) int {
	if size <= 0 {
		return 0
	}
	if value < 0 {
		return 0
	}
	if value >= size {
		return size - 1
	}
	return value
}

func abs64(v int64) int64 {
	if v < 0 {
		return -v
	}
	return v
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
