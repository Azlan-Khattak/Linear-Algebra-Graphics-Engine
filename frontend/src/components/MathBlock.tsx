import katex from 'katex';
import 'katex/dist/katex.min.css';
import { useMemo } from 'react';

interface MathBlockProps {
  tex: string;
  display?: boolean;
  className?: string;
}

export function MathBlock({ tex, display = true, className = '' }: MathBlockProps) {
  const html = useMemo(() => {
    try {
      return katex.renderToString(tex, {
        displayMode: display,
        throwOnError: false,
        strict: false,
      });
    } catch {
      return `<code>${tex}</code>`;
    }
  }, [tex, display]);

  if (!display) {
    return <span className={className} dangerouslySetInnerHTML={{ __html: html }} />;
  }

  return (
    <div
      className={`katex-scroll ${className}`}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
