# From an ink map to a reading

Greek is the first script to consider for the reported Greek Herculaneum passages. The library also contains Latin works. The Challenge identifies PHerc0139 as Philodemus, *On Gods*, Book 8. That title is useful catalogue context. It supplies no missing letters in a crop. PHerc1667 has an organizer-published reading that can help audit a method after its visual predictions are frozen. [Vesuvius Challenge FAQ](https://scrollprize.org/faq) · [Published readings and provenance](https://scrollprize.org/firstscroll)

1. Freeze the scan, winding, UV chart, pixel scale, orientations and preprocessing before transcribing. Supply both raw CT and the frozen ink map. Include a reversed-depth control or a nearby sheet where available.
2. Have two readers independently mark stroke-supported glyphs. Record the scroll, winding, column, line, image bounds and reviewer. Preserve line breaks and unclear characters. Record gaps as gaps. Keep suggested editorial restorations in their own rows.
3. Compare with published papyri only after the visual pass. Use the [Digital Corpus of Literary Papyri](https://www.papyri.info/docs/dclp) for literary comparanda and relevant Greek or Latin material rather than a modern-language dictionary. Keep catalogue identifiers and edition attributions attached to comparisons.
4. A learned recognizer would need aligned images and independently reviewed line transcriptions. Hold out whole scrolls or hands, report character error on supported signs, and track abstention and spurious letters on negative controls. Language-model rescoring belongs after optical recognition. Keep its alternatives separate from the stroke evidence.

## Record a review

Start with [the ledger header](research/reading-ledger.csv). Use the statuses `visible`, `unclear`, `gap`, and `editorial`. Each row identifies a rectangular pixel region in the named image. Leave the reading field empty for gaps. This neutral ledger precedes editorial markup and requires human decisions.

```sh
python tools/reading.py research/reading-ledger.csv transcription-review.md
``

The template is empty because this project has no newly verified reading. The review ledger records the image evidence independently of any editorial restoration.
