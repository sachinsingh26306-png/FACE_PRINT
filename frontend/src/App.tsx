import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { SystemProvider } from "@/context/SystemContext";
import { ThemeProvider } from "@/context/ThemeContext";
import { AppShell } from "@/layouts/AppShell";
import { OverviewPage } from "@/pages/OverviewPage";
import { ScannerPage } from "@/pages/ScannerPage";
import { RecognitionPage } from "@/pages/RecognitionPage";
import { ComparePage } from "@/pages/ComparePage";
import { UniversePage } from "@/pages/UniversePage";
import { AnalyticsPage } from "@/pages/AnalyticsPage";
import { ResearchLabPage } from "@/pages/ResearchLabPage";
import { SettingsPage } from "@/pages/SettingsPage";

export function App() {
  return (
    <ThemeProvider>
      <SystemProvider>
        <BrowserRouter>
          <Routes>
            <Route element={<AppShell />}>
              <Route path="/" element={<OverviewPage />} />
              <Route path="/scanner" element={<ScannerPage />} />
              <Route path="/recognition" element={<RecognitionPage />} />
              <Route path="/compare" element={<ComparePage />} />
              <Route path="/universe" element={<UniversePage />} />
              <Route path="/analytics" element={<AnalyticsPage />} />
              <Route path="/research-lab" element={<ResearchLabPage />} />
              <Route path="/settings" element={<SettingsPage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Route>
          </Routes>
        </BrowserRouter>
      </SystemProvider>
    </ThemeProvider>
  );
}

export default App;
