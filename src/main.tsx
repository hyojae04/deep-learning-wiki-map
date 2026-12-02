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
    {/* 라이트 모드는 그래프 글자·선 대비가 낮아 다크로만 쓴다 (포털·팝업까지 html data-theme로 적용됨) */}
    <Theme theme={themes[defaultThemeSlug]} mode="dark">
      {/* 운영체제에서 '동작 줄이기'를 켜면 애니메이션을 끈다 */}
      <MotionConfig reducedMotion="user">
        <Explorer />
      </MotionConfig>
    </Theme>
  </StrictMode>,
);
