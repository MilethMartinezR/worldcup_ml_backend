---
name: Academic Precision
colors:
  surface: '#f8f9ff'
  surface-dim: '#cbdbf5'
  surface-bright: '#f8f9ff'
  surface-container-lowest: '#ffffff'
  surface-container-low: '#eff4ff'
  surface-container: '#e5eeff'
  surface-container-high: '#dce9ff'
  surface-container-highest: '#d3e4fe'
  on-surface: '#0b1c30'
  on-surface-variant: '#45464d'
  inverse-surface: '#213145'
  inverse-on-surface: '#eaf1ff'
  outline: '#76777d'
  outline-variant: '#c6c6cd'
  surface-tint: '#565e74'
  primary: '#000000'
  on-primary: '#ffffff'
  primary-container: '#131b2e'
  on-primary-container: '#7c839b'
  inverse-primary: '#bec6e0'
  secondary: '#006c49'
  on-secondary: '#ffffff'
  secondary-container: '#6cf8bb'
  on-secondary-container: '#00714d'
  tertiary: '#000000'
  on-tertiary: '#ffffff'
  tertiary-container: '#2a1700'
  on-tertiary-container: '#b87500'
  error: '#ba1a1a'
  on-error: '#ffffff'
  error-container: '#ffdad6'
  on-error-container: '#93000a'
  primary-fixed: '#dae2fd'
  primary-fixed-dim: '#bec6e0'
  on-primary-fixed: '#131b2e'
  on-primary-fixed-variant: '#3f465c'
  secondary-fixed: '#6ffbbe'
  secondary-fixed-dim: '#4edea3'
  on-secondary-fixed: '#002113'
  on-secondary-fixed-variant: '#005236'
  tertiary-fixed: '#ffddb8'
  tertiary-fixed-dim: '#ffb95f'
  on-tertiary-fixed: '#2a1700'
  on-tertiary-fixed-variant: '#653e00'
  background: '#f8f9ff'
  on-background: '#0b1c30'
  surface-variant: '#d3e4fe'
typography:
  display-lg:
    fontFamily: Inter
    fontSize: 48px
    fontWeight: '700'
    lineHeight: 56px
    letterSpacing: -0.02em
  headline-lg:
    fontFamily: Inter
    fontSize: 32px
    fontWeight: '700'
    lineHeight: 40px
    letterSpacing: -0.01em
  headline-lg-mobile:
    fontFamily: Inter
    fontSize: 24px
    fontWeight: '700'
    lineHeight: 32px
  headline-md:
    fontFamily: Inter
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
  title-lg:
    fontFamily: Inter
    fontSize: 20px
    fontWeight: '600'
    lineHeight: 28px
  body-lg:
    fontFamily: Inter
    fontSize: 16px
    fontWeight: '400'
    lineHeight: 24px
  body-md:
    fontFamily: Inter
    fontSize: 14px
    fontWeight: '400'
    lineHeight: 20px
  label-md:
    fontFamily: Inter
    fontSize: 12px
    fontWeight: '600'
    lineHeight: 16px
    letterSpacing: 0.05em
  code-md:
    fontFamily: JetBrains Mono
    fontSize: 14px
    fontWeight: '400'
    lineHeight: 20px
rounded:
  sm: 0.25rem
  DEFAULT: 0.5rem
  md: 0.75rem
  lg: 1rem
  xl: 1.5rem
  full: 9999px
spacing:
  base: 8px
  xs: 4px
  sm: 12px
  md: 24px
  lg: 40px
  xl: 64px
  gutter: 24px
  margin-mobile: 16px
  margin-desktop: 48px
  max-width: 1280px
---

## Brand & Style

The design system is defined by an academic and analytical personality, optimized for clarity, data integrity, and scholarly rigor. It targets researchers, data scientists, and sports analysts who require a high-density information environment that remains legible and professional.

The visual style is **Modern Corporate** with a heavy emphasis on **Minimalism**. It eschews decorative trends like glassmorphism in favor of structural integrity. The interface communicates trust through precise alignment, generous white space, and a restrained color palette that directs focus toward match data and machine learning insights.

## Colors

This design system utilizes a high-contrast light mode palette to ensure maximum readability and accessibility. 

- **Primary & Text:** Deep Slate (#0F172A) serves as the primary anchor for typography and iconography, providing a grounded, authoritative feel.
- **Backgrounds:** The canvas uses a very light grey (#F8FAFC) to reduce eye strain, while component surfaces use pure White (#FFFFFF) to create a clear visual hierarchy.
- **Accents:** Match outcomes and status indicators use a vibrant Emerald (#10B981) for success, Amber (#F59E0B) for warnings or neutral states, and Red (#EF4444) for critical failures or losses. These are calibrated for AA accessibility against white surfaces.
- **Borders:** A subtle Slate-200 (#E2E8F0) is used for structural definition.

## Typography

The design system exclusively utilizes **Inter** for all UI elements to maintain a systematic and utilitarian feel. 

Headlines are set with tighter letter-spacing and bold weights to command attention, while body text uses standard tracking for long-form reading. A monospaced font (JetBrains Mono) is introduced for data-heavy ML outputs or technical parameters. Use `label-md` for secondary metadata and table headers to distinguish them from interactive content.

## Layout & Spacing

The layout follows a **Fixed Grid** system centered on a 1280px container. It employs an 8px spacing scale (2, 4, 8, 16, 24, 32, 48, 64) to ensure mathematical harmony across all components.

- **Desktop:** 12-column grid with 24px gutters and 48px outer margins.
- **Tablet:** 8-column grid with 16px gutters and 24px outer margins.
- **Mobile:** 4-column grid with 16px gutters and 16px outer margins.

The design system prioritizes a structured flow, using vertical rhythm to separate distinct data modules or match categories.

## Elevation & Depth

In this design system, depth is communicated through **Ambient Shadows** and **Tonal Layers** rather than transparency. 

- **Level 0 (Background):** #F8FAFC. Flat.
- **Level 1 (Cards/Surfaces):** White background with a 1px border (#E2E8F0) and a very soft shadow: `0 1px 3px rgba(15, 23, 42, 0.05), 0 1px 2px rgba(15, 23, 42, 0.03)`.
- **Level 2 (Dropdowns/Modals):** White background with a more pronounced elevation: `0 10px 15px -3px rgba(15, 23, 42, 0.08)`.

Avoid any background blurs or frosted effects. Surfaces should feel solid and opaque, reinforcing the academic and stable nature of the product.

## Shapes

The shape language is **Rounded**, using a 0.5rem (8px) base radius for standard components like buttons and input fields. 

- **Small elements (Checkboxes, Tags):** 4px (Soft)
- **Standard elements (Buttons, Inputs, Cards):** 8px (Rounded)
- **Large containers (Modals, Feature Sections):** 16px (Extra Rounded)

This approach softens the analytical nature of the data, making the platform feel approachable without compromising its professional identity.

## Components

### Buttons
Primary buttons use the Primary Slate background with white text. Secondary buttons use a white background with a Slate border. All buttons use the 8px corner radius and a subtle hover transition that darkens the background color by 5%.

### Match Cards
Match cards are the core component. They feature a white surface, Level 1 shadow, and a 1px Slate-200 border. Indicators for win/loss/draw should be placed as small, vibrant pills at the top right or as a vertical left-hand border accent.

### Input Fields
Inputs use a white background and a 1px border. On focus, the border transitions to Primary Slate with a subtle 2px outer glow (ring) of the same color at 10% opacity.

### Data Tables
Tables are designed for high density. Use 12px padding for rows, with a Slate-50 alternating row zebra-stripe for readability. Headers must be in `label-md` uppercase with a Slate-200 bottom border.

### Status Chips
Chips for "Live," "Finished," or "Predicted" should use a light tint of the accent colors (e.g., Emerald-50 background with Emerald-700 text) to ensure they are visible but not overwhelming.