import { BrowserRouter, Routes, Route, Navigate, useLocation } from "react-router-dom";
import { ConfigProvider, App as AntApp, Layout } from "antd";
import zhCN from "antd/locale/zh_CN";
import Header from "@/components/Layout/Header";
import Workshop from "@/pages/Workshop";
import History from "@/pages/History";
import { useLayoutEffect, useSyncExternalStore } from "react";

const motionPreference = window.matchMedia("(prefers-reduced-motion: reduce)");
const subscribeMotion = (listener: () => void) => {
  motionPreference.addEventListener("change", listener);
  return () => motionPreference.removeEventListener("change", listener);
};
const getReducedMotion = () => motionPreference.matches;

function RouteScrollReset() {
  const { pathname } = useLocation();
  useLayoutEffect(() => {
    window.scrollTo({ top: 0, left: 0, behavior: "instant" });
  }, [pathname]);
  return null;
}

export default function App() {
  const reducedMotion = useSyncExternalStore(subscribeMotion, getReducedMotion);
  return (
    <ConfigProvider
      locale={zhCN}
      theme={{
        token: {
          colorPrimary: "#305f87",
          colorInfo: "#305f87",
          colorSuccess: "#47805b",
          colorBgLayout: "#f5f5f5",
          colorText: "#262626",
          colorTextSecondary: "#666666",
          borderRadius: 6,
          fontSize: 14,
          controlHeight: 36,
          motion: !reducedMotion,
          fontFamily: '"Microsoft YaHei", "PingFang SC", sans-serif',
        },
        components: {
          Layout: { headerBg: "#ffffff", headerHeight: 64, bodyBg: "#f5f5f5" },
          Card: { headerFontSize: 15 },
          Menu: { horizontalItemSelectedColor: "#305f87" },
        },
      }}
    >
      <AntApp>
        <BrowserRouter>
          <RouteScrollReset />
          <Layout className="app-layout">
            <a className="skip-link" href="#main-content">
              跳至主要内容
            </a>
            <Header />
            <Layout.Content id="main-content">
              <Routes>
                <Route path="/" element={<Workshop />} />
                <Route path="/history" element={<History />} />
                <Route path="*" element={<Navigate to="/" replace />} />
              </Routes>
            </Layout.Content>
          </Layout>
        </BrowserRouter>
      </AntApp>
    </ConfigProvider>
  );
}
