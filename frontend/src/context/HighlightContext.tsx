import { createContext, useContext, useState } from 'react';
import type { ReactNode } from 'react';
import type { HighlightTarget } from '../types/linearAlgebra';

interface HighlightContextValue {
  highlight: HighlightTarget;
  setHighlight: (target: HighlightTarget) => void;
}

const HighlightContext = createContext<HighlightContextValue>({
  highlight: null,
  setHighlight: () => {},
});

export function HighlightProvider({ children }: { children: ReactNode }) {
  const [highlight, setHighlight] = useState<HighlightTarget>(null);
  return (
    <HighlightContext.Provider value={{ highlight, setHighlight }}>
      {children}
    </HighlightContext.Provider>
  );
}

export function useHighlight() {
  return useContext(HighlightContext);
}
