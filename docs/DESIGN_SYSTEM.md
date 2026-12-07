# Design system

## Palette

| Token | Value | Use |
|---|---|---|
| Primary | `#E8420F` | Main actions, selected states, moderate risk |
| Pressed | `#B8330A` | Hover and pressed actions; high and very high risk |
| Trust accent | `#163A52` | Hero surface, secondary trust cues, focus accents |
| Ink | `#0A0A0A` | Main text, low-risk marks |
| White | `#FFFFFF` | Canvas and inverse text |
| Grey 50 | `#F3F3F3` | Quiet surfaces and very-low risk |
| Grey 200 | `#D9D9D9` | Borders and separators |
| Grey 600 | `#6B6B6B` | Secondary text and supporting marks |

No other colors, gradients, blur, glass effects, neon effects, or UI emoji. Orange remains the action color; navy supports trust and navigation surfaces.

## Typography and spacing

Use Inter for body text and Space Grotesk for headings, with sans-serif fallbacks. The type scale is 12, 14, 16, 20, 24, 32, and 40 px. Use a 4 px spacing base; common gaps are 8, 12, 16, 24, 32, 48, and 64 px. Use generous page margins and clear hierarchy.

## Components

- **Buttons:** square corners, 44 px minimum height, bold text, 16 px horizontal padding. Primary uses red-orange with white text; hover/pressed uses dark red-orange. Secondary uses white, black text, and a grey border.
- **Cards:** white background, 1 px grey border, 0 px radius, 24 px padding. No shadow or blur.
- **Inputs:** white fill, 1 px grey border, 44 px minimum height, visible black focus outline; validation uses text and icon/shape cues as well as color.
- **Badges:** compact text plus a distinct shape or icon. Very Low and Low use black/grey; Moderate uses orange; High and Very High use red-orange.
- **Tables:** aligned headers, black primary text, grey rules, white rows, and grey alternate surfaces only where needed.
- **Progress bars:** 8 px track in `#D9D9D9`, solid status fill, plus a nearby numeric label and risk text. Never communicate risk by color alone.

## Motion and accessibility

Keep movement limited to short fades/slides and restrained number count-up. Respect reduced-motion settings. Preserve keyboard focus, semantic headings, sufficient contrast, and text labels for every risk state.

## Privacy

The analysis interface must state that uploaded content is processed in memory or temporary files and deleted immediately. Persist data only after an explicit Save action.
