import {StrictMode} from 'react';
import {createRoot} from 'react-dom/client';
import {MotionConfig} from 'motion/react';
import '@astryxdesign/core/reset.css';
import '@astryxdesign/core/astryx.css';
import {Theme} from '@astryxdesign/core/theme';
import {themes, defaultThemeSlug} from '../astryx-themes';
import Explorer from './pages/Explorer';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Theme theme={themes[defaultThemeSlug]}>
      {/* 운영체제에서 '동작 줄이기'를 켜면 애니메이션을 끈다 */}
      <MotionConfig reducedMotion="user">
        <Explorer />
      </MotionConfig>
    </Theme>
  </StrictMode>,
);
