interface FaceprintLogoProps {
  size?: number;
  className?: string;
}

export function FaceprintLogo({ size = 28, className = "" }: FaceprintLogoProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <rect width="32" height="32" rx="9" fill="var(--fp-accent)" />
      <path
        d="M16 7.5C11.8 7.5 9.2 10.6 9.2 15C9.2 19.6 12 24.5 16 24.5C20 24.5 22.8 19.6 22.8 15C22.8 10.6 20.2 7.5 16 7.5Z"
        stroke="var(--fp-accent-text)"
        strokeWidth="1.6"
        strokeLinecap="round"
      />
      <circle cx="13.2" cy="14.2" r="1.15" fill="var(--fp-accent-text)" />
      <circle cx="18.8" cy="14.2" r="1.15" fill="var(--fp-accent-text)" />
      <path
        d="M13.5 19.3C14.2 20.1 15 20.5 16 20.5C17 20.5 17.8 20.1 18.5 19.3"
        stroke="var(--fp-accent-text)"
        strokeWidth="1.45"
        strokeLinecap="round"
      />
    </svg>
  );
}
