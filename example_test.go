package voiceprint_test

import (
	"fmt"
	"os"

	"github.com/jespern/voiceprint"
)

// Compare a caller on the phone with a voice enrolled from a reading. The
// samples are mono, in [-1, 1]; telephone audio at 8 kHz is upsampled first.
func Example() {
	f, err := os.Open("3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx")
	if err != nil {
		fmt.Println(err)
		return
	}
	m, err := voiceprint.Load(f)
	f.Close()
	if err != nil {
		fmt.Println(err)
		return
	}
	var readingAloud, phoneCall []float32 // your audio
	enrolled, err := m.Embed(readingAloud, 16000)
	if err != nil {
		fmt.Println(err)
		return
	}
	caller, err := m.Embed(phoneCall, 8000)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("similarity %.2f\n", voiceprint.Similarity(enrolled, caller))
}
