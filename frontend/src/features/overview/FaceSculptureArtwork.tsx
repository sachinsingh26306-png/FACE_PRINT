import { useTheme } from "@/context/ThemeContext";

/**
 * Original matte-porcelain abstract facial sculpture illustration.
 * Uses soft directional gradients, subtle blue rim lighting, and calm concentric
 * contour echoes with no wireframe clutter, no neon, and no rectangular boundary.
 */
export function FaceSculptureArtwork() {
  const { resolved } = useTheme();
  const isDark = resolved === "dark";

  const porcelainHighlight = isDark ? "#3A404B" : "#FFFFFF";
  const porcelainMid = isDark ? "#262A33" : "#ECEFF4";
  const porcelainShadow = isDark ? "#171A20" : "#CBD4E2";
  const blueRim = isDark ? "#8FAEFF" : "#2859D9";
  const haloColor = isDark ? "rgba(143, 174, 255, 0.14)" : "rgba(40, 89, 217, 0.10)";
  const ringStroke = isDark ? "rgba(143, 174, 255, 0.18)" : "rgba(40, 89, 217, 0.12)";
  const softFeature = isDark ? "#1B1E24" : "#BCC7D8";
  const ridgeLight = isDark ? "rgba(255, 255, 255, 0.10)" : "rgba(255, 255, 255, 0.92)";

  return (
    <div
      className="relative mx-auto flex w-full max-w-[440px] items-center justify-center select-none"
      aria-hidden="true"
    >
      <div className="fp-sculpture-float relative w-full">
        <svg
          viewBox="0 0 420 460"
          fill="none"
          xmlns="http://www.w3.org/2000/svg"
          className="h-auto w-full overflow-visible"
        >
          <defs>
            {/* Soft blue-tinted ambient aura behind sculpture */}
            <radialGradient id="fp-aura" cx="50%" cy="46%" r="52%">
              <stop offset="0%" stopColor={haloColor} />
              <stop offset="65%" stopColor={haloColor} stopOpacity="0.35" />
              <stop offset="100%" stopColor={haloColor} stopOpacity="0" />
            </radialGradient>

            {/* Primary matte porcelain surface gradient */}
            <linearGradient id="fp-porcelain-main" x1="120" y1="60" x2="310" y2="380" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor={porcelainHighlight} />
              <stop offset="48%" stopColor={porcelainMid} />
              <stop offset="100%" stopColor={porcelainShadow} />
            </linearGradient>

            {/* Sculpted cheek / brow highlight */}
            <radialGradient id="fp-cheek-glow" cx="38%" cy="32%" r="52%">
              <stop offset="0%" stopColor={ridgeLight} stopOpacity="0.88" />
              <stop offset="55%" stopColor={porcelainMid} stopOpacity="0.15" />
              <stop offset="100%" stopColor={porcelainShadow} stopOpacity="0" />
            </radialGradient>

            {/* Subtle blue directional rim light along right contour */}
            <linearGradient id="fp-rim-blue" x1="305" y1="115" x2="210" y2="375" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor={blueRim} stopOpacity={isDark ? "0.48" : "0.28"} />
              <stop offset="55%" stopColor={blueRim} stopOpacity={isDark ? "0.22" : "0.10"} />
              <stop offset="100%" stopColor={blueRim} stopOpacity="0" />
            </linearGradient>

            {/* Neck ceramic taper */}
            <linearGradient id="fp-neck-grad" x1="170" y1="330" x2="260" y2="420" gradientUnits="userSpaceOnUse">
              <stop offset="0%" stopColor={porcelainMid} />
              <stop offset="100%" stopColor={porcelainShadow} stopOpacity="0.25" />
            </linearGradient>

            {/* Soft drop shadow underneath bust */}
            <radialGradient id="fp-ground-shadow" cx="50%" cy="50%" r="50%">
              <stop offset="0%" stopColor={isDark ? "#000000" : "#8E9DB5"} stopOpacity={isDark ? "0.42" : "0.22"} />
              <stop offset="100%" stopColor={isDark ? "#000000" : "#8E9DB5"} stopOpacity="0" />
            </radialGradient>

            <filter id="fp-soft-blur" x="-25%" y="-25%" width="150%" height="150%">
              <feGaussianBlur stdDeviation="8" />
            </filter>
            <filter id="fp-shadow-blur" x="-30%" y="-30%" width="160%" height="160%">
              <feGaussianBlur stdDeviation="12" />
            </filter>
          </defs>

          {/* Ambient backdrop glow */}
          <circle cx="210" cy="212" r="196" fill="url(#fp-aura)" />

          {/* Minimal concentric contour echoes (restrained, calm geometry) */}
          <ellipse
            cx="210"
            cy="214"
            rx="156"
            ry="178"
            stroke={ringStroke}
            strokeWidth="1"
            strokeOpacity="0.7"
          />
          <ellipse
            cx="210"
            cy="214"
            rx="128"
            ry="149"
            stroke={ringStroke}
            strokeWidth="1"
          />

          {/* Soft ambient shadow on imaginary floor */}
          <ellipse cx="212" cy="412" rx="92" ry="18" fill="url(#fp-ground-shadow)" filter="url(#fp-shadow-blur)" />

          {/* Sculpted abstract neck fading cleanly into background */}
          <path
            d="M174 328 C176 356 170 384 148 408 L272 408 C250 384 244 356 246 328 Z"
            fill="url(#fp-neck-grad)"
          />

          {/* Soft neck chin occlusion shadow */}
          <ellipse
            cx="210"
            cy="352"
            rx="38"
            ry="20"
            fill={softFeature}
            opacity={isDark ? "0.55" : "0.35"}
            filter="url(#fp-soft-blur)"
          />

          {/* Primary matte porcelain head sculpture */}
          <path
            d="M210 64
               C152 64 114 110 112 178
               C110 232 126 286 158 326
               C174 346 192 356 210 356
               C228 356 246 346 262 326
               C294 286 310 232 308 178
               C306 110 268 64 210 64 Z"
            fill="url(#fp-porcelain-main)"
          />

          {/* Soft directional porcelain highlight overlay */}
          <path
            d="M210 64
               C152 64 114 110 112 178
               C110 232 126 286 158 326
               C174 346 192 356 210 356
               C228 356 246 346 262 326
               C294 286 310 232 308 178
               C306 110 268 64 210 64 Z"
            fill="url(#fp-cheek-glow)"
          />

          {/* Sculpted brow-to-nose shadow plane (gentle three-quarter depth) */}
          <path
            d="M210 118
               C236 118 258 134 268 158
               C248 150 226 154 218 174
               C213 188 214 212 222 232
               C226 242 220 250 208 252
               C204 252 200 251 196 250
               C204 244 206 234 204 220
               C200 194 198 172 192 158
               C184 146 168 144 152 152
               C164 128 184 118 210 118 Z"
            fill={softFeature}
            opacity={isDark ? "0.42" : "0.26"}
            filter="url(#fp-soft-blur)"
          />

          {/* Delicate porcelain nose bridge highlight */}
          <path
            d="M208 158 C206 186 205 212 208 238"
            stroke={ridgeLight}
            strokeWidth="7"
            strokeLinecap="round"
            opacity={isDark ? "0.45" : "0.85"}
            filter="url(#fp-soft-blur)"
          />

          {/* Soft recessed orbital planes */}
          <ellipse cx="174" cy="184" rx="22" ry="11" fill={softFeature} opacity={isDark ? "0.35" : "0.24"} filter="url(#fp-soft-blur)" />
          <ellipse cx="246" cy="184" rx="22" ry="11" fill={softFeature} opacity={isDark ? "0.40" : "0.26"} filter="url(#fp-soft-blur)" />

          {/* Serene sculpted eye curves */}
          <path
            d="M156 185 C166 179 182 179 191 185"
            stroke={isDark ? "#A1A7B2" : "#7D8A9E"}
            strokeWidth="1.6"
            strokeLinecap="round"
            opacity="0.6"
          />
          <path
            d="M229 185 C238 179 254 179 264 185"
            stroke={isDark ? "#A1A7B2" : "#7D8A9E"}
            strokeWidth="1.6"
            strokeLinecap="round"
            opacity="0.6"
          />

          {/* Subtle cheekbone contour arcs */}
          <path
            d="M138 226 C152 246 168 256 186 260"
            stroke={ridgeLight}
            strokeWidth="6"
            strokeLinecap="round"
            opacity={isDark ? "0.22" : "0.55"}
            filter="url(#fp-soft-blur)"
          />

          {/* Minimal sculpted mouth plane */}
          <path
            d="M182 288 C194 294 202 295 210 295 C218 295 226 294 238 288"
            stroke={isDark ? "#7F8796" : "#8B98AC"}
            strokeWidth="1.6"
            strokeLinecap="round"
            opacity="0.55"
          />
          <ellipse cx="210" cy="303" rx="18" ry="6" fill={softFeature} opacity={isDark ? "0.35" : "0.22"} filter="url(#fp-soft-blur)" />

          {/* Delicate blue-tinted porcelain rim light along right silhouette */}
          <path
            d="M294 128 C306 164 310 218 294 268 C280 310 256 340 226 353"
            stroke="url(#fp-rim-blue)"
            strokeWidth="3.5"
            strokeLinecap="round"
          />

          {/* Restrained inner facial contour arc echo */}
          <ellipse
            cx="210"
            cy="210"
            rx="80"
            ry="104"
            stroke={blueRim}
            strokeWidth="1"
            strokeOpacity={isDark ? "0.18" : "0.10"}
            strokeDasharray="3 5"
          />
        </svg>
      </div>
    </div>
  );
}
