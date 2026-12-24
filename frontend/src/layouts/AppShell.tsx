import { useState } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";
import { AnimatePresence, motion } from "motion/react";
import { Menu, Plus, Settings, X } from "lucide-react";
import { FaceprintLogo } from "@/components/FaceprintLogo";
import { useReducedMotion } from "@/hooks/useReducedMotion";

const NAV_ITEMS = [
  { path: "/", label: "Home", end: true },
  { path: "/recognition", label: "Recognize" },
  { path: "/compare", label: "Compare" },
  { path: "/universe", label: "Universe" },
  { path: "/analytics", label: "Insights" },
  { path: "/research-lab", label: "Research Lab" },
] as const;

export function AppShell() {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const location = useLocation();
  const reducedMotion = useReducedMotion();

  const showAddFaceCta = location.pathname !== "/" && location.pathname !== "/scanner";

  return (
    <div
      className="flex min-h-screen w-full flex-col"
      style={{ backgroundColor: "var(--fp-bg)", color: "var(--fp-text)" }}
    >
      {/* Minimal horizontal navigation bar */}
      <header
        className="sticky top-0 z-40 w-full backdrop-blur-md"
        style={{
          backgroundColor: "var(--fp-nav-bg)",
          borderBottom: "1px solid var(--fp-divider)",
        }}
      >
        <div className="mx-auto flex h-16 w-full max-w-[1280px] items-center justify-between gap-6 px-5 sm:px-8">
          {/* Left: minimal symbol and wordmark */}
          <Link
            to="/"
            onClick={() => setMobileMenuOpen(false)}
            className="flex shrink-0 items-center gap-2.5 text-[16px] font-semibold tracking-[-0.02em]"
            style={{ color: "var(--fp-text)" }}
          >
            <FaceprintLogo size={26} />
            <span>Faceprint</span>
          </Link>

          {/* Center: understated navigation links (desktop) */}
          <nav
            aria-label="Primary"
            className="hidden items-center gap-7 md:flex"
          >
            {NAV_ITEMS.map(({ path, label, ...rest }) => {
              const isEnd = "end" in rest ? rest.end : false;
              return (
                <NavLink
                  key={path}
                  to={path}
                  end={isEnd}
                  className="relative py-1 text-[14px] font-medium transition-colors duration-150"
                  style={({ isActive }) => ({
                    color: isActive ? "var(--fp-text)" : "var(--fp-text-secondary)",
                  })}
                >
                  {({ isActive }) => (
                    <>
                      <span>{label}</span>
                      {isActive && (
                        <motion.span
                          layoutId="fp-nav-underline"
                          transition={{ duration: reducedMotion ? 0 : 0.2, ease: [0.22, 1, 0.36, 1] }}
                          className="absolute -bottom-[19px] left-0 right-0 h-[2px] rounded-full"
                          style={{ backgroundColor: "var(--fp-accent)" }}
                        />
                      )}
                    </>
                  )}
                </NavLink>
              );
            })}
          </nav>

          {/* Right: settings icon & contextual enrollment CTA */}
          <div className="flex shrink-0 items-center gap-2">
            {showAddFaceCta && (
              <Link
                to="/scanner"
                className="hidden h-9 items-center gap-1.5 rounded-[12px] px-3.5 text-[13px] font-medium transition-opacity duration-150 hover:opacity-90 sm:inline-flex"
                style={{
                  backgroundColor: "var(--fp-accent)",
                  color: "var(--fp-accent-text)",
                }}
              >
                <Plus className="h-4 w-4" strokeWidth={2} />
                Add face
              </Link>
            )}

            <NavLink
              to="/settings"
              aria-label="Settings"
              title="Settings"
              className="flex h-9 w-9 items-center justify-center rounded-full transition-colors duration-150"
              style={({ isActive }) => ({
                color: isActive ? "var(--fp-accent)" : "var(--fp-text-secondary)",
                backgroundColor: isActive ? "var(--fp-selected-bg)" : "transparent",
              })}
            >
              <Settings className="h-[18px] w-[18px]" strokeWidth={1.75} />
            </NavLink>

            <button
              type="button"
              onClick={() => setMobileMenuOpen((v) => !v)}
              aria-label={mobileMenuOpen ? "Close menu" : "Open menu"}
              aria-expanded={mobileMenuOpen}
              className="flex h-9 w-9 items-center justify-center rounded-full md:hidden"
              style={{ color: "var(--fp-text)" }}
            >
              {mobileMenuOpen ? (
                <X className="h-5 w-5" strokeWidth={1.75} />
              ) : (
                <Menu className="h-5 w-5" strokeWidth={1.75} />
              )}
            </button>
          </div>
        </div>

        {/* Mobile dropdown navigation */}
        <AnimatePresence>
          {mobileMenuOpen && (
            <motion.nav
              initial={reducedMotion ? false : { opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: "auto" }}
              exit={reducedMotion ? undefined : { opacity: 0, height: 0 }}
              transition={{ duration: reducedMotion ? 0 : 0.18 }}
              aria-label="Mobile"
              className="overflow-hidden md:hidden"
              style={{
                backgroundColor: "var(--fp-surface)",
                borderTop: "1px solid var(--fp-divider)",
              }}
            >
              <div className="flex flex-col px-5 py-3">
                {NAV_ITEMS.map(({ path, label, ...rest }) => {
                  const isEnd = "end" in rest ? rest.end : false;
                  return (
                    <NavLink
                      key={path}
                      to={path}
                      end={isEnd}
                      onClick={() => setMobileMenuOpen(false)}
                      className="rounded-[10px] px-3 py-2.5 text-[15px] font-medium"
                      style={({ isActive }) => ({
                        color: isActive ? "var(--fp-accent)" : "var(--fp-text)",
                        backgroundColor: isActive ? "var(--fp-selected-bg)" : "transparent",
                      })}
                    >
                      {label}
                    </NavLink>
                  );
                })}
                <NavLink
                  to="/scanner"
                  onClick={() => setMobileMenuOpen(false)}
                  className="mt-2 flex h-11 items-center justify-center gap-2 rounded-[12px] text-[14px] font-medium"
                  style={{
                    backgroundColor: "var(--fp-accent)",
                    color: "var(--fp-accent-text)",
                  }}
                >
                  <Plus className="h-4 w-4" strokeWidth={2} />
                  Add your face
                </NavLink>
              </div>
            </motion.nav>
          )}
        </AnimatePresence>
      </header>

      {/* Main content workspace */}
      <main className="flex w-full flex-1 flex-col">
        <AnimatePresence mode="wait" initial={false}>
          <motion.div
            key={location.pathname}
            initial={reducedMotion ? false : { opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={reducedMotion ? undefined : { opacity: 0 }}
            transition={{ duration: reducedMotion ? 0 : 0.2, ease: [0.22, 1, 0.36, 1] }}
            className="flex flex-1 flex-col"
          >
            <Outlet />
          </motion.div>
        </AnimatePresence>
      </main>
    </div>
  );
}
