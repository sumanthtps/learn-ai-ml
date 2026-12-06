import {useLocation} from '@docusaurus/router';
import {createContext, useContext, useEffect, useState, type Dispatch, type ReactNode, type SetStateAction} from 'react';
import {createPortal} from 'react-dom';

type Tool = 'study' | 'ai' | null;

const FloatingToolsContext = createContext<{
  active: Tool;
  setActive: Dispatch<SetStateAction<Tool>>;
  dock: HTMLDivElement | null;
} | null>(null);

export function FloatingToolsProvider({children}: {children: ReactNode}) {
  const {pathname} = useLocation();
  const [active, setActive] = useState<Tool>(null);
  const [dock, setDock] = useState<HTMLDivElement | null>(null);
  useEffect(() => setActive(null), [pathname]);

  return (
    <FloatingToolsContext.Provider value={{active, setActive, dock}}>
      {children}
      <div ref={setDock} className="floating-tool-dock" role="group" aria-label="Page tools" />
    </FloatingToolsContext.Provider>
  );
}

export function useFloatingTools() {
  const context = useContext(FloatingToolsContext);
  if (!context) throw new Error('Floating tools must be inside FloatingToolsProvider.');
  return context;
}

export function FloatingLauncher({children}: {children: ReactNode}) {
  const {dock} = useFloatingTools();
  return dock ? createPortal(children, dock) : null;
}
