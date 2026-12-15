import { useEffect, useRef, type ReactNode } from "react";
import { X } from "lucide-react";

export function Dialog({ label, variant = "", onClose, children }: {
  label: string; variant?: string; onClose: () => void; children: ReactNode;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const node = ref.current!;
    node.showModal();
    node.querySelector<HTMLElement>("[data-focus]")?.focus();
    return () => { node.close(); };
  }, []);
  return <dialog className={"focus-dialog " + variant} ref={ref} aria-label={label}
    onCancel={e => { e.preventDefault(); onClose(); }}
    onClick={e => { if (e.target === ref.current) onClose(); }}>
    <div className="dialog-shell">
      <div className="dialog-header">
        <h2>{label}</h2>
        <button className="icon" type="button" aria-label="关闭" onClick={onClose}><X size={19}/></button>
      </div>
      {children}
    </div>
  </dialog>;
}
