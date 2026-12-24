# Design System

FACEPRINT targets the visual language of precision scientific software: restrained contrast, hairline structural borders, zero decorative clutter, and intentional cyan accents reserved for active states and primary focal cues.

## Color Tokens

| Role | Token | Value |
| --- | --- | --- |
| Primary Background | `--color-bg-primary` | `#080A0D` |
| Secondary Background | `--color-bg-secondary` | `#0D1117` |
| Elevated Surface | `--color-bg-elevated` | `#121820` |
| Primary Text | `--color-text-primary` | `#F2F5F7` |
| Secondary Text | `--color-text-secondary` | `#8B98A8` |
| Accent Cyan | `--color-accent-cyan` | `#38D9F5` |
| Success | `--color-status-success` | `#42D6A4` |
| Error | `--color-status-error` | `#F06474` |
| Subtle Border | `--color-border-subtle` | `rgba(255, 255, 255, 0.08)` |

## Typography

All fonts are bundled locally via `@fontsource/*`:

- **Display / Headings**: `Space Grotesk` (400, 500, 600, 700)
- **Interface / Body**: `Inter` (400, 500, 600)
- **Technical / Telemetry**: `JetBrains Mono` (400, 500)

## Layout & Spacing

- Full-viewport application shell (`h-screen overflow-hidden`) with collapsible left sidebar (`228px` expanded / `64px` collapsed), compact `56px` top status bar, and independently scrollable main workspace.
- Built on an 8px spacing rhythm (`gap-2`, `gap-4`, `p-4`, `p-5`) with crisp `1px` borders and zero oversized drop shadows or glassmorphism.
- No horizontal scrolling on standard desktop resolutions (`1366×768`, `1440×900`, `1920×1080`).

## Motion Guidelines

- Route transitions: `180ms` opacity/vertical settle via `motion/react`.
- Sidebar expansion & active indicator movement: `200–220ms` cubic-bezier `[0.22, 1, 0.36, 1]`.
- Continuous procedural 3D motion: low-cost gentle oscillation and scan line sweep.
- Full `prefers-reduced-motion` support stops continuous 3D motion and collapses CSS/Motion transitions.
