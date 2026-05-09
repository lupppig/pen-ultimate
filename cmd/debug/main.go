package main

import (
	"image"
	"image/png"
	"os"

	"sketch/internal/filter"
	"sketch/internal/io"
)

func main() {
	img, _ := io.LoadImage("/tmp/test_med.jpg")
	
	grayscale := filter.Grayscale16(img)
	saveGray16(grayscale, "/tmp/step1_gray.png")
	
	corrected := filter.GammaCorrect16(grayscale, 1.15)
	saveGray16(corrected, "/tmp/step2_gamma.png")
	
	workingImg := filter.ResizeLanczos(corrected, 2400)
	saveGray16(workingImg, "/tmp/step3_resize.png")
	
	toneMap := filter.GenerateToneMap(workingImg)
	saveGray16(toneMap, "/tmp/step4_tonemap.png")
}

func saveGray16(img *image.Gray16, path string) {
	f, _ := os.Create(path)
	png.Encode(f, img)
	f.Close()
}
