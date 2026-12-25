import * as SliderPrimitive from "@radix-ui/react-slider";

interface SliderProps {
  id?: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onValueChange: (value: number) => void;
  disabled?: boolean;
  ariaLabel: string;
}

export function Slider({
  id,
  value,
  min,
  max,
  step = 1,
  onValueChange,
  disabled,
  ariaLabel,
}: SliderProps) {
  return (
    <SliderPrimitive.Root
      id={id}
      value={[value]}
      min={min}
      max={max}
      step={step}
      disabled={disabled}
      aria-label={ariaLabel}
      onValueChange={(vals) => {
        if (vals.length > 0) {
          onValueChange(vals[0]);
        }
      }}
      className="relative flex h-5 w-full touch-none select-none items-center"
    >
      <SliderPrimitive.Track
        className="relative h-1.5 w-full grow overflow-hidden rounded-full"
        style={{ backgroundColor: "var(--bg-active)" }}
      >
        <SliderPrimitive.Range
          className="absolute h-full rounded-full"
          style={{ backgroundColor: "var(--accent-highlight)" }}
        />
      </SliderPrimitive.Track>
      <SliderPrimitive.Thumb
        className="block h-4 w-4 rounded-full border-2 transition-colors duration-150"
        style={{
          backgroundColor: "var(--text-primary)",
          borderColor: "var(--accent-solid)",
        }}
      />
    </SliderPrimitive.Root>
  );
}
