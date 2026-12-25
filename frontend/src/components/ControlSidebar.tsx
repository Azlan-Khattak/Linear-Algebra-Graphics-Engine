import { FileUp, Plus, Sliders, Upload } from 'lucide-react';
import { useState } from 'react';
import { apiClient } from '../api/client';
import type { Dimension, ShapePayload, TransformSpec } from '../types/linearAlgebra';

interface ControlSidebarProps {
  dim: Dimension;
  shapes: ShapePayload[];
  selectedShapeName: string;
  customShape: ShapePayload | null;
  onSelectBuiltinShape: (name: string) => void;
  onSetCustomShape: (shape: ShapePayload) => void;
  onAddStep: (step: Omit<TransformSpec, 'id'>) => void;
  applyInverse: boolean;
  onToggleInverse: (v: boolean) => void;
  showBasis: boolean;
  onToggleBasis: (v: boolean) => void;
  showGrid: boolean;
  onToggleGrid: (v: boolean) => void;
  showSubspaces: boolean;
  onToggleSubspaces: (v: boolean) => void;
  showPerspective: boolean;
  onTogglePerspective: (v: boolean) => void;
  cameraD: number;
  onChangeCameraD: (v: number) => void;
}

const SAMPLE_SVG = `<svg viewBox="0 0 100 100"><path d="M 50 5 L 63 38 L 98 38 L 70 59 L 80 93 L 50 72 L 20 93 L 30 59 L 2 38 L 37 38 Z"/></svg>`;
const SAMPLE_OBJ = `# Tetrahedron\nv 0 1.4 0\nv -1 -0.8 1\nv 1 -0.8 1\nv 0 -0.8 -1.2\nf 1 2 3\nf 1 3 4\nf 1 4 2\nf 2 4 3`;

export function ControlSidebar({
  dim,
  shapes,
  selectedShapeName,
  customShape,
  onSelectBuiltinShape,
  onSetCustomShape,
  onAddStep,
  applyInverse,
  onToggleInverse,
  showBasis,
  onToggleBasis,
  showGrid,
  onToggleGrid,
  showSubspaces,
  onToggleSubspaces,
  showPerspective,
  onTogglePerspective,
  cameraD,
  onChangeCameraD,
}: ControlSidebarProps) {
  // Custom asset import UI
  const [importOpen, setImportOpen] = useState(false);
  const [importTab, setImportTab] = useState<'polygon' | 'svg' | 'obj'>('polygon');
  const [polyText, setPolyText] = useState('0, 0; 2.5, 0; 2.5, 1.2; 1.25, 2.2; 0, 1.2');
  const [svgText, setSvgText] = useState(SAMPLE_SVG);
  const [objText, setObjText] = useState(SAMPLE_OBJ);
  const [importError, setImportError] = useState<string | null>(null);
  const [importing, setImporting] = useState(false);

  // Transform Builder state (2D)
  const [op2d, setOp2d] = useState('rotate');
  const [angle2d, setAngle2d] = useState(45);
  const [tx2d, setTx2d] = useState(2.0);
  const [ty2d, setTy2d] = useState(1.0);
  const [sx2d, setSx2d] = useState(1.5);
  const [sy2d, setSy2d] = useState(0.75);
  const [kx2d, setKx2d] = useState(0.5);
  const [ky2d, setKy2d] = useState(0.0);
  const [refMode2d, setRefMode2d] = useState('x_axis');
  const [refAng2d, setRefAng2d] = useState(30);
  const [projMode2d, setProjMode2d] = useState('line_angle');
  const [projAng2d, setProjAng2d] = useState(35);
  const [c2, setC2] = useState({ a11: 1, a12: 0.5, a21: 0, a22: 1, tx: 0, ty: 0 });

  // Transform Builder state (3D)
  const [op3d, setOp3d] = useState('rotate_y');
  const [angle3d, setAngle3d] = useState(30);
  const [t3, setT3] = useState({ tx: 1.0, ty: 0.5, tz: -1.0 });
  const [s3, setS3] = useState({ sx: 1.5, sy: 1.0, sz: 0.75 });
  const [sh3, setSh3] = useState({ xy: 0.5, xz: 0.0 });
  const [refPlane3d, setRefPlane3d] = useState('xy');
  const [projTarget3d, setProjTarget3d] = useState('xy_plane');
  const [c3, setC3] = useState([
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ]);

  const handleImportSubmit = async () => {
    setImportError(null);
    setImporting(true);
    try {
      if (dim === 2 && importTab === 'polygon') {
        const shape = await apiClient.parsePolygon(polyText, true, 'Custom 2D Polygon');
        onSetCustomShape(shape);
      } else if (dim === 2 && importTab === 'svg') {
        const shape = await apiClient.parseSvg(svgText, 'Imported SVG');
        onSetCustomShape(shape);
      } else {
        const shape = await apiClient.parseObj(objText, 'Imported 3D OBJ');
        onSetCustomShape(shape);
      }
      setImportOpen(false);
    } catch (err) {
      setImportError(err instanceof Error ? err.message : 'Failed to parse custom asset.');
    } finally {
      setImporting(false);
    }
  };

  const handleFileUpload = async (file: File | undefined) => {
    if (!file) return;
    const text = await file.text();
    if (dim === 2) {
      setImportTab('svg');
      setSvgText(text);
    } else {
      setImportTab('obj');
      setObjText(text);
    }
  };

  const handleAdd = () => {
    if (dim === 2) {
      if (op2d === 'rotate') {
        onAddStep({ type: 'rotate', label: `Rotate ${angle2d}°`, params: { angle: angle2d } });
      } else if (op2d === 'translate') {
        onAddStep({ type: 'translate', label: `Translate (${tx2d}, ${ty2d})`, params: { tx: tx2d, ty: ty2d } });
      } else if (op2d === 'scale') {
        onAddStep({ type: 'scale', label: `Scale (${sx2d}, ${sy2d})`, params: { sx: sx2d, sy: sy2d } });
      } else if (op2d === 'shear') {
        onAddStep({ type: 'shear', label: `Shear (${kx2d}, ${ky2d})`, params: { kx: kx2d, ky: ky2d } });
      } else if (op2d === 'reflect') {
        onAddStep({
          type: 'reflect',
          label: `Reflect (${refMode2d}${refMode2d === 'line_angle' ? ` ${refAng2d}°` : ''})`,
          params: { mode: refMode2d, angle: refAng2d },
        });
      } else if (op2d === 'project') {
        onAddStep({
          type: 'project',
          label: `Project (${projMode2d}${projMode2d === 'line_angle' ? ` ${projAng2d}°` : ''})`,
          params: { mode: projMode2d, angle: projAng2d },
        });
      } else {
        onAddStep({ type: 'custom', label: 'Custom 2D Affine', params: { ...c2 } });
      }
    } else {
      if (op3d === 'rotate_x' || op3d === 'rotate_y' || op3d === 'rotate_z') {
        const axis = op3d.slice(-1).toUpperCase();
        onAddStep({ type: op3d, label: `Rotate ${axis} ${angle3d}°`, params: { angle: angle3d } });
      } else if (op3d === 'translate') {
        onAddStep({
          type: 'translate',
          label: `Translate (${t3.tx}, ${t3.ty}, ${t3.tz})`,
          params: { ...t3 },
        });
      } else if (op3d === 'scale') {
        onAddStep({
          type: 'scale',
          label: `Scale (${s3.sx}, ${s3.sy}, ${s3.sz})`,
          params: { ...s3 },
        });
      } else if (op3d === 'shear') {
        onAddStep({
          type: 'shear',
          label: `Shear (xy=${sh3.xy}, xz=${sh3.xz})`,
          params: { ...sh3 },
        });
      } else if (op3d === 'reflect') {
        onAddStep({ type: 'reflect', label: `Reflect (${refPlane3d})`, params: { plane: refPlane3d } });
      } else if (op3d === 'project') {
        onAddStep({ type: 'project', label: `Project (${projTarget3d})`, params: { target: projTarget3d } });
      } else {
        onAddStep({ type: 'custom', label: 'Custom 3D Affine', params: { A: c3, b: [0, 0, 0] } });
      }
    }
  };

  const inputCls =
    'w-full rounded-md border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-800 px-2.5 py-1.5 text-xs text-slate-900 dark:text-slate-100 focus:outline-none focus:ring-2 focus:ring-blue-500';

  return (
    <aside className="w-full lg:w-[290px] xl:w-[310px] shrink-0 flex flex-col gap-4">
      {/* 1. Workspace & Shape */}
      <section className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">
            1. Geometric Object (D)
          </h2>
          <button
            type="button"
            onClick={() => {
              setImportTab(dim === 2 ? 'svg' : 'obj');
              setImportOpen((v) => !v);
            }}
            className="inline-flex items-center gap-1 text-[11px] font-medium text-blue-600 dark:text-blue-400 hover:underline"
          >
            <FileUp className="w-3.5 h-3.5" />
            {dim === 2 ? 'Import SVG / Poly' : 'Import .OBJ'}
          </button>
        </div>

        <select
          value={customShape ? '__custom__' : selectedShapeName}
          onChange={(e) => {
            if (e.target.value !== '__custom__') {
              onSelectBuiltinShape(e.target.value);
            }
          }}
          className={inputCls}
          aria-label="Select Geometric Object"
        >
          {shapes.map((s) => (
            <option key={s.name} value={s.name}>
              {s.name}
            </option>
          ))}
          {customShape && <option value="__custom__">★ {customShape.name}</option>}
        </select>

        {importOpen && (
          <div className="rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/60 p-3 space-y-2.5">
            {dim === 2 ? (
              <div className="flex gap-1">
                {(['polygon', 'svg'] as const).map((t) => (
                  <button
                    key={t}
                    type="button"
                    onClick={() => setImportTab(t)}
                    className={`flex-1 py-1 text-[11px] font-semibold rounded ${
                      importTab === t
                        ? 'bg-blue-600 text-white'
                        : 'bg-white dark:bg-slate-800 text-slate-600 dark:text-slate-300 border border-slate-200 dark:border-slate-700'
                    }`}
                  >
                    {t === 'polygon' ? 'Vertices' : 'SVG Path'}
                  </button>
                ))}
              </div>
            ) : (
              <div className="text-[11px] font-semibold text-slate-600 dark:text-slate-300">
                Wavefront .OBJ 3D Mesh
              </div>
            )}

            <label className="flex items-center justify-center gap-1.5 py-1.5 px-2 rounded border border-dashed border-slate-300 dark:border-slate-600 text-[11px] text-slate-600 dark:text-slate-300 cursor-pointer hover:border-blue-400">
              <Upload className="w-3.5 h-3.5" />
              <span>Upload {dim === 2 ? '.svg' : '.obj'} file</span>
              <input
                type="file"
                accept={dim === 2 ? '.svg,image/svg+xml' : '.obj,.txt'}
                className="hidden"
                onChange={(e) => void handleFileUpload(e.target.files?.[0])}
              />
            </label>

            {dim === 2 && importTab === 'polygon' ? (
              <textarea
                rows={3}
                value={polyText}
                onChange={(e) => setPolyText(e.target.value)}
                className={`${inputCls} font-mono text-[11px]`}
                placeholder="0,0; 2,0; 1,2"
              />
            ) : dim === 2 ? (
              <textarea
                rows={3}
                value={svgText}
                onChange={(e) => setSvgText(e.target.value)}
                className={`${inputCls} font-mono text-[11px]`}
                placeholder='<svg><path d="M 0 0 L 10 0 L 5 10 Z"/></svg>'
              />
            ) : (
              <textarea
                rows={4}
                value={objText}
                onChange={(e) => setObjText(e.target.value)}
                className={`${inputCls} font-mono text-[11px]`}
                placeholder="v 0 0 0&#10;v 1 0 0&#10;f 1 2 3"
              />
            )}

            {importError && <p className="text-[11px] text-rose-600 dark:text-rose-400">{importError}</p>}

            <button
              type="button"
              disabled={importing}
              onClick={() => void handleImportSubmit()}
              className="w-full py-1.5 rounded-md bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold transition disabled:opacity-50"
            >
              {importing ? 'Parsing…' : 'Load Custom Mesh'}
            </button>
          </div>
        )}
      </section>

      {/* 2. Add Transformation */}
      <section className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm space-y-3">
        <h2 className="text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">
          2. Add Transformation ({dim === 2 ? '3×3' : '4×4'})
        </h2>

        {dim === 2 ? (
          <>
            <select
              value={op2d}
              onChange={(e) => setOp2d(e.target.value)}
              className={inputCls}
              aria-label="2D Transformation Type"
            >
              <option value="rotate">Rotation</option>
              <option value="translate">Translation</option>
              <option value="scale">Scaling</option>
              <option value="shear">Shear</option>
              <option value="reflect">Reflection</option>
              <option value="project">Projection (Singular)</option>
              <option value="custom">Custom 2D Matrix</option>
            </select>

            {op2d === 'rotate' && (
              <label className="block space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-600 dark:text-slate-300">Angle θ</span>
                  <span className="font-mono font-semibold">{angle2d}°</span>
                </div>
                <input
                  type="range"
                  min={-180}
                  max={180}
                  step={5}
                  value={angle2d}
                  onChange={(e) => setAngle2d(Number(e.target.value))}
                  className="w-full accent-blue-600"
                />
              </label>
            )}

            {op2d === 'translate' && (
              <div className="grid grid-cols-2 gap-2">
                <label className="text-xs space-y-1">
                  <span className="text-slate-500">tx (b₁)</span>
                  <input type="number" step={0.5} value={tx2d} onChange={(e) => setTx2d(Number(e.target.value))} className={inputCls} />
                </label>
                <label className="text-xs space-y-1">
                  <span className="text-slate-500">ty (b₂)</span>
                  <input type="number" step={0.5} value={ty2d} onChange={(e) => setTy2d(Number(e.target.value))} className={inputCls} />
                </label>
              </div>
            )}

            {op2d === 'scale' && (
              <div className="grid grid-cols-2 gap-2">
                <label className="text-xs space-y-1">
                  <span className="text-slate-500">sx</span>
                  <input type="number" step={0.25} value={sx2d} onChange={(e) => setSx2d(Number(e.target.value))} className={inputCls} />
                </label>
                <label className="text-xs space-y-1">
                  <span className="text-slate-500">sy</span>
                  <input type="number" step={0.25} value={sy2d} onChange={(e) => setSy2d(Number(e.target.value))} className={inputCls} />
                </label>
              </div>
            )}

            {op2d === 'shear' && (
              <div className="grid grid-cols-2 gap-2">
                <label className="text-xs space-y-1">
                  <span className="text-slate-500">kx (horiz)</span>
                  <input type="number" step={0.25} value={kx2d} onChange={(e) => setKx2d(Number(e.target.value))} className={inputCls} />
                </label>
                <label className="text-xs space-y-1">
                  <span className="text-slate-500">ky (vert)</span>
                  <input type="number" step={0.25} value={ky2d} onChange={(e) => setKy2d(Number(e.target.value))} className={inputCls} />
                </label>
              </div>
            )}

            {op2d === 'reflect' && (
              <div className="space-y-2">
                <select value={refMode2d} onChange={(e) => setRefMode2d(e.target.value)} className={inputCls}>
                  <option value="x_axis">x₁-axis</option>
                  <option value="y_axis">x₂-axis</option>
                  <option value="y_eq_x">Line y = x</option>
                  <option value="y_eq_neg_x">Line y = -x</option>
                  <option value="origin">Origin</option>
                  <option value="line_angle">Line at angle θ</option>
                </select>
                {refMode2d === 'line_angle' && (
                  <label className="block space-y-1">
                    <div className="flex justify-between text-xs">
                      <span>Line angle θ</span>
                      <span className="font-mono">{refAng2d}°</span>
                    </div>
                    <input type="range" min={-90} max={90} step={5} value={refAng2d} onChange={(e) => setRefAng2d(Number(e.target.value))} className="w-full accent-blue-600" />
                  </label>
                )}
              </div>
            )}

            {op2d === 'project' && (
              <div className="space-y-2">
                <select value={projMode2d} onChange={(e) => setProjMode2d(e.target.value)} className={inputCls}>
                  <option value="line_angle">Line at angle θ (Rank 1)</option>
                  <option value="x_axis">x₁-axis (Rank 1)</option>
                  <option value="y_axis">x₂-axis (Rank 1)</option>
                  <option value="origin">Origin (Rank 0)</option>
                </select>
                {projMode2d === 'line_angle' && (
                  <label className="block space-y-1">
                    <div className="flex justify-between text-xs">
                      <span>Line angle θ</span>
                      <span className="font-mono">{projAng2d}°</span>
                    </div>
                    <input type="range" min={-90} max={90} step={5} value={projAng2d} onChange={(e) => setProjAng2d(Number(e.target.value))} className="w-full accent-blue-600" />
                  </label>
                )}
              </div>
            )}

            {op2d === 'custom' && (
              <div className="grid grid-cols-3 gap-1.5">
                {(['a11', 'a12', 'tx', 'a21', 'a22', 'ty'] as const).map((k) => (
                  <label key={k} className="text-[11px] space-y-0.5">
                    <span className="text-slate-500">{k}</span>
                    <input
                      type="number"
                      step={0.5}
                      value={c2[k]}
                      onChange={(e) => setC2((prev) => ({ ...prev, [k]: Number(e.target.value) }))}
                      className={inputCls}
                    />
                  </label>
                ))}
              </div>
            )}
          </>
        ) : (
          <>
            <select
              value={op3d}
              onChange={(e) => setOp3d(e.target.value)}
              className={inputCls}
              aria-label="3D Transformation Type"
            >
              <option value="rotate_y">Rotate Y</option>
              <option value="rotate_x">Rotate X</option>
              <option value="rotate_z">Rotate Z</option>
              <option value="translate">Translation</option>
              <option value="scale">Scaling</option>
              <option value="shear">Shear</option>
              <option value="reflect">Reflection</option>
              <option value="project">Projection (Singular)</option>
              <option value="custom">Custom 3D Matrix</option>
            </select>

            {(op3d === 'rotate_x' || op3d === 'rotate_y' || op3d === 'rotate_z') && (
              <label className="block space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-600 dark:text-slate-300">Angle θ</span>
                  <span className="font-mono font-semibold">{angle3d}°</span>
                </div>
                <input
                  type="range"
                  min={-180}
                  max={180}
                  step={5}
                  value={angle3d}
                  onChange={(e) => setAngle3d(Number(e.target.value))}
                  className="w-full accent-blue-600"
                />
              </label>
            )}

            {op3d === 'translate' && (
              <div className="grid grid-cols-3 gap-1.5">
                {(['tx', 'ty', 'tz'] as const).map((k) => (
                  <label key={k} className="text-xs space-y-1">
                    <span className="text-slate-500">{k}</span>
                    <input type="number" step={0.5} value={t3[k]} onChange={(e) => setT3((p) => ({ ...p, [k]: Number(e.target.value) }))} className={inputCls} />
                  </label>
                ))}
              </div>
            )}

            {op3d === 'scale' && (
              <div className="grid grid-cols-3 gap-1.5">
                {(['sx', 'sy', 'sz'] as const).map((k) => (
                  <label key={k} className="text-xs space-y-1">
                    <span className="text-slate-500">{k}</span>
                    <input type="number" step={0.25} value={s3[k]} onChange={(e) => setS3((p) => ({ ...p, [k]: Number(e.target.value) }))} className={inputCls} />
                  </label>
                ))}
              </div>
            )}

            {op3d === 'shear' && (
              <div className="grid grid-cols-2 gap-2">
                <label className="text-xs space-y-1">
                  <span className="text-slate-500">xy</span>
                  <input type="number" step={0.25} value={sh3.xy} onChange={(e) => setSh3((p) => ({ ...p, xy: Number(e.target.value) }))} className={inputCls} />
                </label>
                <label className="text-xs space-y-1">
                  <span className="text-slate-500">xz</span>
                  <input type="number" step={0.25} value={sh3.xz} onChange={(e) => setSh3((p) => ({ ...p, xz: Number(e.target.value) }))} className={inputCls} />
                </label>
              </div>
            )}

            {op3d === 'reflect' && (
              <select value={refPlane3d} onChange={(e) => setRefPlane3d(e.target.value)} className={inputCls}>
                <option value="xy">xy-plane</option>
                <option value="xz">xz-plane</option>
                <option value="yz">yz-plane</option>
                <option value="origin">Origin</option>
              </select>
            )}

            {op3d === 'project' && (
              <select value={projTarget3d} onChange={(e) => setProjTarget3d(e.target.value)} className={inputCls}>
                <option value="xy_plane">xy-plane (Rank 2)</option>
                <option value="xz_plane">xz-plane (Rank 2)</option>
                <option value="yz_plane">yz-plane (Rank 2)</option>
                <option value="x_axis">x-axis (Rank 1)</option>
                <option value="y_axis">y-axis (Rank 1)</option>
                <option value="z_axis">z-axis (Rank 1)</option>
                <option value="origin">Origin (Rank 0)</option>
              </select>
            )}

            {op3d === 'custom' && (
              <div className="grid grid-cols-3 gap-1">
                {c3.map((row, r) =>
                  row.map((val, c) => (
                    <input
                      key={`${r}-${c}`}
                      type="number"
                      step={0.5}
                      value={val}
                      onChange={(e) => {
                        const next = c3.map((rr) => [...rr]);
                        next[r][c] = Number(e.target.value);
                        setC3(next);
                      }}
                      className={`${inputCls} text-center`}
                    />
                  )),
                )}
              </div>
            )}
          </>
        )}

        <button
          type="button"
          onClick={handleAdd}
          className="w-full inline-flex items-center justify-center gap-1.5 py-2 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-xs font-semibold shadow-sm transition"
        >
          <Plus className="w-4 h-4" />
          <span>Add to Pipeline</span>
        </button>
      </section>

      {/* 3. Display & Inverse Controls */}
      <section className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4 shadow-sm space-y-2.5">
        <div className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400">
          <Sliders className="w-3.5 h-3.5" />
          <span>3. Display &amp; Undo Controls</span>
        </div>

        <label className="flex items-center justify-between text-xs cursor-pointer py-1">
          <span className="font-medium text-slate-700 dark:text-slate-200">Apply Inverse Undo (M⁻¹)</span>
          <input
            type="checkbox"
            checked={applyInverse}
            onChange={(e) => onToggleInverse(e.target.checked)}
            className="h-4 w-4 accent-blue-600 rounded"
          />
        </label>

        <label className="flex items-center justify-between text-xs cursor-pointer py-1">
          <span className="text-slate-600 dark:text-slate-300">
            Show Basis Vectors {dim === 2 && <span className="text-[10px] text-blue-500">(draggable)</span>}
          </span>
          <input
            type="checkbox"
            checked={showBasis}
            onChange={(e) => onToggleBasis(e.target.checked)}
            className="h-4 w-4 accent-blue-600 rounded"
          />
        </label>

        {dim === 2 && (
          <label className="flex items-center justify-between text-xs cursor-pointer py-1">
            <span className="text-slate-600 dark:text-slate-300">Show Deforming Grid</span>
            <input
              type="checkbox"
              checked={showGrid}
              onChange={(e) => onToggleGrid(e.target.checked)}
              className="h-4 w-4 accent-blue-600 rounded"
            />
          </label>
        )}

        <label className="flex items-center justify-between text-xs cursor-pointer py-1">
          <span className="text-slate-600 dark:text-slate-300">Show Col(A) / Nul(A)</span>
          <input
            type="checkbox"
            checked={showSubspaces}
            onChange={(e) => onToggleSubspaces(e.target.checked)}
            className="h-4 w-4 accent-blue-600 rounded"
          />
        </label>

        {dim === 3 && (
          <div className="pt-1 border-t border-slate-100 dark:border-slate-800 space-y-2">
            <label className="flex items-center justify-between text-xs cursor-pointer py-1">
              <span className="font-medium text-slate-700 dark:text-slate-200">3D Perspective Projection</span>
              <input
                type="checkbox"
                checked={showPerspective}
                onChange={(e) => onTogglePerspective(e.target.checked)}
                className="h-4 w-4 accent-orange-500 rounded"
              />
            </label>
            {showPerspective && (
              <label className="block space-y-1">
                <div className="flex justify-between text-xs">
                  <span className="text-slate-500">Camera Distance d</span>
                  <span className="font-mono font-semibold text-orange-600 dark:text-orange-400">
                    {cameraD.toFixed(1)}
                  </span>
                </div>
                <input
                  type="range"
                  min={3.5}
                  max={25}
                  step={0.5}
                  value={cameraD}
                  onChange={(e) => onChangeCameraD(Number(e.target.value))}
                  className="w-full accent-orange-500"
                />
              </label>
            )}
          </div>
        )}
      </section>
    </aside>
  );
}
