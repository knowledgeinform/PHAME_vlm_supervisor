# Windchill RAG Flow

This document focuses on the retrieval pipeline implemented in [phame/haystack/windchill_rag.py](../phame/haystack/windchill_rag.py).

## Module Flow

```mermaid
graph TD
    ResolveInputs[Resolve Windchill export directory and CSV path] --> LoadCsvRows[Load Windchill CSV rows]
    LoadCsvRows --> DiscoverAssets[Walk export directory and discover STEP plus standalone PNG/JPG assets]
    DiscoverAssets --> CanonicalizeNames[Canonicalize model names into stable part card ids]

    CanonicalizeNames --> BuildCsvBranch[Build CSV-derived text views]
    BuildCsvBranch --> BuildTexts[Build part card text, tabular text, and front end tokens]
    BuildTexts --> BuildReferences[Create WindchillReference part cards]

    DiscoverAssets --> PngBranch[Collect standalone PNG/JPG reference images]
    PngBranch --> BuildReferences

    DiscoverAssets --> StepRenderDecision{Does the part card have a STEP file?}
    StepRenderDecision -->|Yes| RenderSvg[Render canonical SVG views with CadQuery]
    RenderSvg --> RasterizePng[Convert SVG views to PNG with Playwright]
    RasterizePng --> BuildReferences
    StepRenderDecision -->|No| BuildReferences

    BuildReferences --> Catalog[Collect part cards into WindchillReferenceCatalog]
    Catalog --> LazyIndex[WindchillReferenceStore lazily initializes on first query]

    LazyIndex --> EncoderDecision{Are CLIP dependencies available?}
    EncoderDecision -->|Yes| BuildEmbeddings[Build text and image embeddings in a shared space]
    EncoderDecision -->|No| LexicalFallback[Use lexical token overlap fallback]

    BuildEmbeddings --> QueryInputs[chat_vlm passes user text, user image paths, or both]
    QueryInputs --> QueryTextEncoding[Encode user text query]
    QueryInputs --> QueryImageEncoding[Encode user image query]
    QueryTextEncoding --> ScoreFusion[Compute score fusion across CSV text, standalone PNGs, and STEP-derived PNG renders]
    QueryImageEncoding --> ScoreFusion
    ScoreFusion --> RankedResults[Return ranked WindchillReference matches]

    LexicalFallback --> RankedResults
    RankedResults --> PromptFormatting[Format part cards for the Windchill designer and CAD agents]
```

## Reading Guide

- `WindchillReference`
  - One multimodal part card.
- `WindchillReferenceCatalog`
  - The loaded corpus of part cards plus simple lookup maps.
- `WindchillReferenceStore`
  - The lazy retrieval engine that builds embeddings and answers queries.
- Retrieval branches
  - CSV/tabular text from the Windchill export CSV.
  - Standalone PNG/JPG reference images found beside the export data.
  - STEP geometry rendered into canonical PNG views.
- Query fusion
  - User text and user image inputs from `chat_vlm` are each compared against all three branches, then fused into one score per part card.
- `main()`
  - Offline helper used to precompute STEP-derived SVG and PNG renders.

## Part Card Assembly

Each Windchill reference keeps two text views derived from the same CSV row:

- `part_card_text`
  - An enriched retrieval view that combines the raw CSV fields with synthesized tokens.
- `tabular_text`
  - A straight structured rendering of the CSV row without the extra token layer.

The token assembly in `build_part_card_tokens(...)` pulls signal from four sources:

- Program token
  - `program_<normalized program>`
- Model identifier tokens
  - `modeltok_<piece>` tokens from the normalized model name split on underscores and punctuation
- Feature phrase tokens
  - phrase matches from the description such as `shape_bracket`, `hole_tapped`, `pattern_rectangular`, `iface_lid`
- Fastener and dimension tokens
  - normalized tokens extracted from the description such as `fastener_m3`, `fastener_num_8`, `dim_2_inch`, `dim_25_mm`

The goal is to give the embedding model two complementary text branches:

- `part_card_text` helps semantic retrieval by exposing normalized engineering cues that may not appear consistently in the CSV wording
- `tabular_text` stays closer to the literal row content and helps when exact field text matters more than token enrichment

Example CSV row:

```text
Model: ENC-145-LID
Program: Radar Housing
Description: Aluminum enclosure lid with M3 tapped holes on a 2 inch rectangular pattern
```

Straight tabular text:

```text
[TABULAR_ROW]
[MODEL] ENC-145-LID
[PROGRAM] Radar Housing
[DESCRIPTION] Aluminum enclosure lid with M3 tapped holes on a 2 inch rectangular pattern
```

Enriched part card text:

```text
[PART_CARD]
[MODEL] ENC-145-LID
[PROGRAM] Radar Housing
[TOKENS] fastener_m3 dim_2_inch hole_tapped iface_lid modeltok_145 modeltok_enc modeltok_lid pattern_rectangular program_radar_housing
[DESCRIPTION] Aluminum enclosure lid with M3 tapped holes on a 2 inch rectangular pattern
```

## Fusion Math

For each reference part card `i`, the retrieval store keeps three aligned embedding rows:

- CSV-derived part-card text embedding
- CSV-derived tabular text embedding
- pooled image embedding built from standalone PNG/JPG references and STEP-derived PNG renders

Definitions:

- $q_t$
  - the encoded text-query vector
- $q_v$
  - the encoded image-query vector, obtained by mean-pooling the user image embeddings when image inputs are present
- $e_{\mathrm{card}}[i]$
  - the part-card text embedding for reference $i$
- $e_{\mathrm{tab}}[i]$
  - the tabular CSV embedding for reference $i$
- $e_{\mathrm{img}}[i]$
  - the pooled image embedding for reference $i$

The inner-product scores are:

$$s_{\mathrm{text,card}}[i] = \langle e_{\mathrm{card}}[i], q_t \rangle$$

$$s_{\mathrm{text,tab}}[i] = \langle e_{\mathrm{tab}}[i], q_t \rangle$$

$$s_{\mathrm{text,img}}[i] = \langle e_{\mathrm{img}}[i], q_t \rangle$$

and, if user image inputs are present,

$$s_{\mathrm{img,card}}[i] = \langle e_{\mathrm{card}}[i], q_v \rangle$$

$$s_{\mathrm{img,tab}}[i] = \langle e_{\mathrm{tab}}[i], q_v \rangle$$

$$s_{\mathrm{img,img}}[i] = \langle e_{\mathrm{img}}[i], q_v \rangle$$

The fused score for reference $i$ is the weighted sum

$$S[i] =
w_{\mathrm{text,card}}\, s_{\mathrm{text,card}}[i]
+ w_{\mathrm{text,tab}}\, s_{\mathrm{text,tab}}[i]
+ w_{\mathrm{text,img}}\, s_{\mathrm{text,img}}[i]
+ w_{\mathrm{img,card}}\, s_{\mathrm{img,card}}[i]
+ w_{\mathrm{img,tab}}\, s_{\mathrm{img,tab}}[i]
+ w_{\mathrm{img,img}}\, s_{\mathrm{img,img}}[i]$$

Here $\langle a, b \rangle$ denotes the inner product between vectors $a$ and $b$.

If no text query is present, the text-query terms are omitted. If no image query is present, the image-query terms are omitted. The retrieval store then ranks references by descending $S[i]$.

### Parameter Table

| Symbol | Math notation | Code name / source | Meaning |
| --- | --- | --- | --- |
| `i` | $i$ | reference row index | One Windchill part card in the catalog |
| `q_t` | $q_t$ | `q_text` | Encoded user text-query vector |
| `q_v` | $q_v$ | `q_img` | Mean-pooled encoded user image-query vector |
| `e_card[i]` | $e_{\mathrm{card}}[i]$ | `self._part_card_embeddings[i]` | Embedding of the free-text part-card description |
| `e_tab[i]` | $e_{\mathrm{tab}}[i]$ | `self._tabular_embeddings[i]` | Embedding of the CSV/tabular text view |
| `e_img[i]` | $e_{\mathrm{img}}[i]$ | `self._image_embeddings[i]` | Pooled image embedding from standalone PNG/JPG references plus STEP-derived PNG renders |
| `s_text_card[i]` | $s_{\mathrm{text,card}}[i]$ | `text_card_scores[i]` | Text-query to part-card similarity |
| `s_text_tab[i]` | $s_{\mathrm{text,tab}}[i]$ | `tabular_scores[i]` | Text-query to tabular-text similarity |
| `s_text_img[i]` | $s_{\mathrm{text,img}}[i]$ | `image_scores[i]` | Text-query to pooled-image similarity |
| `s_img_card[i]` | $s_{\mathrm{img,card}}[i]$ | `image_to_card_scores[i]` | Image-query to part-card similarity |
| `s_img_tab[i]` | $s_{\mathrm{img,tab}}[i]$ | `image_to_tabular_scores[i]` | Image-query to tabular-text similarity |
| `s_img_img[i]` | $s_{\mathrm{img,img}}[i]$ | `image_to_image_scores[i]` | Image-query to pooled-image similarity |
| `w_text_card` | $w_{\mathrm{text,card}}$ | `FusionWeights.text_query_card_text` | Weight on text-query to part-card similarity |
| `w_text_tab` | $w_{\mathrm{text,tab}}$ | `FusionWeights.text_query_tabular` | Weight on text-query to tabular-text similarity |
| `w_text_img` | $w_{\mathrm{text,img}}$ | `FusionWeights.text_query_image` | Weight on text-query to pooled-image similarity |
| `w_img_card` | $w_{\mathrm{img,card}}$ | `FusionWeights.image_query_card_text` | Weight on image-query to part-card similarity |
| `w_img_tab` | $w_{\mathrm{img,tab}}$ | `FusionWeights.image_query_tabular` | Weight on image-query to tabular-text similarity |
| `w_img_img` | $w_{\mathrm{img,img}}$ | `FusionWeights.image_query_image` | Weight on image-query to pooled-image similarity |
| `S[i]` | $S[i]$ | `total_scores[i]` | Final fused score used for ranking |
