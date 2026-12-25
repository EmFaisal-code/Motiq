import * as SwitchPrimitive from "@radix-ui/react-switch";

interface SwitchProps {
  id: string;
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
  disabled?: boolean;
  ariaLabel?: string;
}

export function Switch({ id, checked, onCheckedChange, disabled, ariaLabel }: SwitchProps) {
  return (
    <SwitchPrimitive.Root
      id={id}
      checked={checked}
      onCheckedChange={onCheckedChange}
      disabled={disabled}
      aria-label={ariaLabel}
      className="relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors duration-150"
      style={{
        backgroundColor: checked ? "var(--accent-solid)" : "var(--bg-canvas)",
        borderColor: checked ? "var(--accent-solid)" : "var(--border-strong)",
      }}
    >
      <SwitchPrimitive.Thumb
        className="block h-3.5 w-3.5 rounded-full transition-transform duration-150"
        style={{
          backgroundColor: checked ? "var(--accent-fg)" : "var(--text-secondary)",
          transform: checked ? "translateX(17px)" : "translateX(2px)",
        }}
      />
    </SwitchPrimitive.Root>
  );
}
