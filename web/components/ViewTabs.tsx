type View<T extends string> = { id: T; label: string };

export function ViewTabs<T extends string>({ label, views, selected, select, className = "" }: {
  label: string;
  views: readonly View<T>[];
  selected: T;
  select: (view: T) => void;
  className?: string;
}) {
  return (
    <div role="group" aria-label={label} className={`flex min-w-0 flex-wrap items-center gap-1 rounded-xl border border-line bg-tint/[0.025] p-1 ${className}`}>
      {views.map(({ id, label: text }) => (
        <button key={id} type="button" aria-pressed={id === selected} onClick={() => select(id)}
          className="app-nav-item rounded-lg px-2.5 py-2 text-sm text-ink-2 transition-colors hover:bg-tint/[0.05] hover:text-ink aria-pressed:bg-tint/[0.09] aria-pressed:font-medium aria-pressed:text-ink sm:px-3">
          {text}
        </button>
      ))}
    </div>
  );
}
