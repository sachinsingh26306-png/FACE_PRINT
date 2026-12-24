import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, GitCompareArrows, Orbit, ScanFace } from "lucide-react";
import { FaceSculptureArtwork } from "@/features/overview/FaceSculptureArtwork";
import { listParticipants } from "@/services/api";
import type { ParticipantSummary } from "@/types/api";

function getInitials(name: string): string {
  return name
    .trim()
    .split(/\s+/)
    .slice(0, 2)
    .map((part) => part[0]?.toUpperCase() ?? "")
    .join("");
}

export function OverviewPage() {
  const [participants, setParticipants] = useState<ParticipantSummary[]>([]);

  useEffect(() => {
    void listParticipants()
      .then(setParticipants)
      .catch(() => {
        // Stay calm and silent on homepage if API is temporarily unavailable
      });
  }, []);

  const hasProfiles = participants.length > 0;

  return (
    <div className="mx-auto flex w-full max-w-[1280px] flex-1 flex-col justify-center px-5 py-10 sm:px-8 lg:py-16">
      {/* Main balanced two-column hero */}
      <section className="grid items-center gap-12 lg:grid-cols-12 lg:gap-16">
        {/* Left area: clear headline, calm description, two clean actions */}
        <div className="lg:col-span-7">
          <h1
            className="text-[clamp(2.5rem,5vw,3.5rem)] font-semibold leading-[1.08] tracking-[-0.03em]"
            style={{ color: "var(--fp-text)" }}
          >
            Face recognition,
            <br />
            made simple.
          </h1>

          <p
            className="mt-5 max-w-[440px] text-[17px] leading-[1.6]"
            style={{ color: "var(--fp-text-secondary)" }}
          >
            Register your face, compare profiles and explore your facial data.
          </p>

          <div className="mt-8 flex flex-wrap items-center gap-3">
            <Link
              to="/scanner"
              className="inline-flex h-12 items-center justify-center rounded-[14px] px-6 text-[15px] font-medium transition-opacity duration-150 hover:opacity-90"
              style={{
                backgroundColor: "var(--fp-accent)",
                color: "var(--fp-accent-text)",
                boxShadow: "var(--fp-shadow-sm)",
              }}
            >
              {hasProfiles ? "Add another face" : "Add your face"}
            </Link>

            <Link
              to="/recognition"
              className="inline-flex h-12 items-center justify-center rounded-[14px] px-6 text-[15px] font-medium transition-colors duration-150"
              style={{
                backgroundColor: "var(--fp-surface)",
                color: "var(--fp-text)",
                border: "1px solid var(--fp-divider)",
                boxShadow: "var(--fp-shadow-sm)",
              }}
            >
              Recognize a face
            </Link>
          </div>
        </div>

        {/* Right area: matte porcelain facial sculpture (~42% width) */}
        <div className="flex justify-center lg:col-span-5 lg:justify-end">
          <FaceSculptureArtwork />
        </div>
      </section>

      {/* Returning users: quick access to enrolled profiles */}
      {hasProfiles && (
        <section
          className="mt-14 pt-8"
          style={{ borderTop: "1px solid var(--fp-divider)" }}
        >
          <div className="mb-4 flex items-center justify-between gap-4">
            <h2
              className="text-[15px] font-medium"
              style={{ color: "var(--fp-text)" }}
            >
              Saved profiles
            </h2>
            <Link
              to="/settings#participants"
              className="text-[13px] font-medium transition-opacity hover:opacity-80"
              style={{ color: "var(--fp-accent)" }}
            >
              Manage all
            </Link>
          </div>
          <div className="flex flex-wrap gap-3">
            {participants.slice(0, 6).map((person) => (
              <Link
                key={person.id}
                to={`/scanner?participant=${encodeURIComponent(person.id)}`}
                className="flex items-center gap-3 rounded-[14px] px-3.5 py-2.5 transition-colors duration-150"
                style={{
                  backgroundColor: "var(--fp-surface)",
                  border: "1px solid var(--fp-divider)",
                }}
              >
                <span
                  className="flex h-8 w-8 items-center justify-center rounded-full text-[12px] font-medium"
                  style={{
                    backgroundColor: "var(--fp-selected-bg)",
                    color: "var(--fp-accent)",
                  }}
                >
                  {getInitials(person.display_name) || "?"}
                </span>
                <span
                  className="text-[14px] font-medium"
                  style={{ color: "var(--fp-text)" }}
                >
                  {person.display_name}
                </span>
              </Link>
            ))}
          </div>
        </section>
      )}

      {/* Three restrained functional shortcuts */}
      <section
        className="mt-14 grid gap-4 pt-8 sm:grid-cols-3"
        style={{ borderTop: hasProfiles ? undefined : "1px solid var(--fp-divider)" }}
      >
        <Link
          to="/recognition"
          className="group flex items-start justify-between rounded-[16px] p-5 transition-colors duration-150"
          style={{
            backgroundColor: "var(--fp-surface)",
            border: "1px solid var(--fp-divider)",
          }}
        >
          <div>
            <ScanFace
              className="h-5 w-5"
              strokeWidth={1.7}
              style={{ color: "var(--fp-accent)" }}
            />
            <div
              className="mt-3 text-[15px] font-medium"
              style={{ color: "var(--fp-text)" }}
            >
              Recognize
            </div>
            <p
              className="mt-1 text-[13px] leading-relaxed"
              style={{ color: "var(--fp-text-secondary)" }}
            >
              Identify saved profiles using your camera.
            </p>
          </div>
          <ArrowRight
            className="mt-0.5 h-4 w-4 shrink-0 transition-transform duration-150 group-hover:translate-x-0.5"
            style={{ color: "var(--fp-text-secondary)" }}
          />
        </Link>

        <Link
          to="/compare"
          className="group flex items-start justify-between rounded-[16px] p-5 transition-colors duration-150"
          style={{
            backgroundColor: "var(--fp-surface)",
            border: "1px solid var(--fp-divider)",
          }}
        >
          <div>
            <GitCompareArrows
              className="h-5 w-5"
              strokeWidth={1.7}
              style={{ color: "var(--fp-accent)" }}
            />
            <div
              className="mt-3 text-[15px] font-medium"
              style={{ color: "var(--fp-text)" }}
            >
              Compare
            </div>
            <p
              className="mt-1 text-[13px] leading-relaxed"
              style={{ color: "var(--fp-text-secondary)" }}
            >
              Check how closely two faces match.
            </p>
          </div>
          <ArrowRight
            className="mt-0.5 h-4 w-4 shrink-0 transition-transform duration-150 group-hover:translate-x-0.5"
            style={{ color: "var(--fp-text-secondary)" }}
          />
        </Link>

        <Link
          to="/universe"
          className="group flex items-start justify-between rounded-[16px] p-5 transition-colors duration-150"
          style={{
            backgroundColor: "var(--fp-surface)",
            border: "1px solid var(--fp-divider)",
          }}
        >
          <div>
            <Orbit
              className="h-5 w-5"
              strokeWidth={1.7}
              style={{ color: "var(--fp-accent)" }}
            />
            <div
              className="mt-3 text-[15px] font-medium"
              style={{ color: "var(--fp-text)" }}
            >
              Universe
            </div>
            <p
              className="mt-1 text-[13px] leading-relaxed"
              style={{ color: "var(--fp-text-secondary)" }}
            >
              Explore your facial data in space.
            </p>
          </div>
          <ArrowRight
            className="mt-0.5 h-4 w-4 shrink-0 transition-transform duration-150 group-hover:translate-x-0.5"
            style={{ color: "var(--fp-text-secondary)" }}
          />
        </Link>
      </section>
    </div>
  );
}
