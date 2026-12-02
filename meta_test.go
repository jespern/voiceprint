package voiceprint

import "testing"

func TestSubtractsMean(t *testing.T) {
	for _, c := range []struct {
		md   map[string]string
		want bool
		err  bool
	}{
		{map[string]string{"framework": "3d-speaker", "feature_normalize_type": "global-mean"}, true, false},
		{map[string]string{"framework": "wespeaker"}, true, false}, // as WeSpeaker's runtime does
		{map[string]string{"framework": "nemo"}, false, false},
		{map[string]string{}, false, false},
		{map[string]string{"feature_normalize_type": "per-utterance-cmvn"}, false, true},
	} {
		got, err := subtractsMean(c.md)
		if got != c.want || (err != nil) != c.err {
			t.Errorf("%v: %v %v", c.md, got, err)
		}
	}
}
