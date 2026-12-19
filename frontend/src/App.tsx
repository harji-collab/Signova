import { lazy, Suspense } from "react";
import { Layout } from "./components/Layout";
import { LoadingPanel } from "./components/ui";
import { AppProvider, useApp } from "./context/AppContext";

const Overview = lazy(() => import("./pages/Overview"));
const SignToVoice = lazy(() => import("./pages/SignToVoice"));
const VoiceToSign = lazy(() => import("./pages/VoiceToSign"));
const TrainingStudio = lazy(() => import("./pages/TrainingStudio"));
const ModelIntelligence = lazy(() => import("./pages/ModelIntelligence"));
const SignDictionary = lazy(() => import("./pages/SignDictionary"));
const Settings = lazy(() => import("./pages/Settings"));

function ActiveSection() {
  const { page } = useApp();
  return (
    <Suspense fallback={<LoadingPanel label="Loading workspace…" />}>
      {page === "overview" && <Overview />}
      {page === "sign-to-voice" && <SignToVoice />}
      {page === "voice-to-sign" && <VoiceToSign />}
      {page === "training-studio" && <TrainingStudio />}
      {page === "model-intelligence" && <ModelIntelligence />}
      {page === "sign-dictionary" && <SignDictionary />}
      {page === "settings" && <Settings />}
    </Suspense>
  );
}

export default function App() {
  return (
    <AppProvider>
      <Layout>
        <ActiveSection />
      </Layout>
    </AppProvider>
  );
}
