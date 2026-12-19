export function BrandMark({ className = "h-7 w-7" }: { className?: string }) {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 32 32"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      <rect width="32" height="32" rx="8" fill="#171923" />
      <path
        d="M16 5.5L25 9.2V16.2C25 21.4 21.1 25.6 16 27C10.9 25.6 7 21.4 7 16.2V9.2L16 5.5Z"
        stroke="#315EFB"
        strokeWidth="2"
        fill="#1F2C5C"
      />
      <circle cx="16" cy="13" r="2.1" fill="#FFFFFF" />
      <circle cx="11.4" cy="18.6" r="1.7" fill="#9BB6FF" />
      <circle cx="20.6" cy="18.6" r="1.7" fill="#9BB6FF" />
      <path
        d="M14.9 14.5L12.5 17.3M17.1 14.5L19.5 17.3M13.1 18.6H18.9"
        stroke="#9BB6FF"
        strokeWidth="1.35"
        strokeLinecap="round"
      />
    </svg>
  );
}
