"""A19 reuses only matching recorded prompts, never fabricates model text."""
import copy
import hashlib
import json
import unittest
from unittest.mock import patch

from src.agent.state import EpisodeState
from src.agent.trace import to_trace_record
from src.app.service_b.offline import run_episode
from src.app.service_b.replay import ReplayError, replay_episode, apply_call, read_json, relative_key
from src.app.service_b.runtime import Resources
from src.agent.config import AgentConfig
from tests.service_b_helpers import ScriptedModel, ScriptedRetriever, catalog


class ContinuedRanking(ScriptedModel):
    def __init__(self, reverse=True):
        super().__init__();self.reverse=reverse

    def generate(self,prompt):
        if 'Output format: {"action": "rank_candidates"' in prompt:
            import re
            ids=[int(x) for x in re.findall(r'^\[(\d+)\]',prompt,re.M)]
            if self.reverse:ids.reverse()
            return json.dumps({'action':'rank_candidates','movie_ids':ids+[ids[-1]]})
        return super().generate(prompt)


class ReplayTest(unittest.TestCase):
    def test_json_evidence_is_always_read_as_utf8(self):
        from pathlib import Path

        with patch.object(Path, 'read_text', autospec=True,
                          return_value='{"title":"Montaña"}') as mocked:
            self.assertEqual(read_json('evidence.json')['title'], 'Montaña')
        self.assertEqual(mocked.call_args.kwargs, {'encoding': 'utf-8'})

    def test_prepared_plan_paths_use_portable_forward_slashes(self):
        from pathlib import Path

        root = Path('prepared-root')
        path = root / 'checkpoint-750' / 'prepared' / 'user-1.json'
        self.assertEqual(relative_key(path, root),
                         'checkpoint-750/prepared/user-1.json')

    def record(self,model=None):
        self.catalog=catalog();self.profile={'user_id':1,'text':'Comedy','history_movie_ids':[1]}
        self.pool=list(range(2,52))
        resources=Resources(model or ContinuedRanking(),ScriptedRetriever(),self.catalog,
            AgentConfig(explanation_failure_policy='template',grounding_policy='flag'),{'request_timeout_seconds':10})
        pred,trace,episode,audit=run_episode(resources,self.profile,self.pool,{},'validation')
        return {'user_id':1,'prediction':pred,'trace':trace,'episode':episode,'evidence':audit}

    def replay(self,record,policy='stop_rule'):
        return replay_episode(record,self.profile,self.pool,self.catalog,policy=policy)

    def test_strict_baseline_reproduces_trace_without_inference(self):
        source=self.record();prepared=self.replay(source,'off')
        self.assertIsNone(prepared['job'])
        self.assertEqual(to_trace_record(EpisodeState.from_dict(prepared['state'])),source['trace'])

    def test_changed_top_ten_requires_new_explanation_prompt(self):
        source=self.record();prepared=self.replay(source)
        job=prepared['job'];self.assertIsNotNone(job)
        self.assertEqual(job['movie_ids'],list(range(51,41,-1)))
        self.assertNotEqual(job['prompt_sha256'],job['original_prompt_sha256'])
        self.assertEqual(len(prepared['reused_calls']),3)
        decision=prepared['state']['decisions'][-1]
        self.assertEqual(decision['repair'],'stop_rule');self.assertFalse(decision['valid'])
        self.assertTrue(source['trace']['termination_reason']=='fallback')
        self.assertEqual(source,prepared['source'])

    def test_identical_explanation_prompt_is_reused_without_new_call(self):
        source=self.record(ContinuedRanking(reverse=False));prepared=self.replay(source)
        self.assertIsNone(prepared['job'])
        self.assertEqual(len(prepared['reused_calls']),4)
        self.assertEqual(prepared['state']['termination_reason'],'recommend')

    def test_source_raw_output_tampering_is_rejected(self):
        source=self.record();source['evidence']['model_call_audit'][0]['raw_text']+='x'
        with self.assertRaisesRegex(ReplayError,'raw-output hash'):self.replay(source)

    def test_changed_control_prompt_is_not_reused(self):
        source=self.record();source['evidence']['model_call_audit'][0]['prompt_sha256']='a'*64
        with self.assertRaisesRegex(ReplayError,'earlier prompt'):self.replay(source)

    def test_changed_model_action_sequence_is_rejected(self):
        source=self.record();source['evidence']['telemetry']['decisions'][0]['task']='rank_candidates'
        with self.assertRaisesRegex(ReplayError,'action sequence'):self.replay(source)

    def test_a18_is_explicitly_excluded(self):
        source=self.record()
        with self.assertRaisesRegex(ReplayError,'A18 is excluded'):self.replay(source,'stop_rule_and_completion')

    def test_regenerated_explanation_failure_uses_existing_labelled_fallback(self):
        prepared=self.replay(self.record());state=EpisodeState.from_dict(prepared['state'])
        finished=apply_call(state,{'error_type':'TimeoutError','error_message':'new explanation timed out'},self.catalog)
        self.assertEqual(finished.phase,'done')
        self.assertEqual(finished.events[-1]['source'],'catalog_metadata_fallback')
        self.assertEqual(len(finished.events[-1]['explanations']),10)
        self.assertEqual(finished.ranked,list(reversed(self.pool)))

    def test_baseline_source_records_are_not_modified(self):
        source=self.record();original=copy.deepcopy(source)
        self.replay(source);self.assertEqual(source,original)

    def pipeline(self):
        from pathlib import Path
        import tempfile
        from src.app.service_b.replay import digest
        from src.app.service_b.offline import source_snapshot
        from src.retrieval.online import canonical, file_hash
        self.tmp = tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name);prepared_root=root/'prepared';prepared_root.mkdir()
        original=self.record()
        documents=root/'documents.jsonl';documents.write_bytes(b''.join(canonical(r) for r in self.catalog.values()))
        profiles=root/'profiles.jsonl';profiles.write_bytes(canonical(self.profile))
        b3=root/'b3.jsonl';b3.write_bytes(canonical({'user_id':1,'method':'embedding','split':'validation','recommendations':[
            {'movie_id':mid,'rank':i+1,'score':1.0} for i,mid in enumerate(self.pool)]}))
        hashes={};items=[]
        for checkpoint in (750,1000,1250):
            item=self.replay(original);item['checkpoint']=checkpoint
            item['source_freeze']={'checkpoint_files':{'adapter':'synthetic'}}
            job=item['job'];job.update(checkpoint=checkpoint,checkpoint_files_sha256=digest({'adapter':'synthetic'}),
                required_model_settings={'device':'cuda'},remaining_episode_seconds=5)
            job['job_sha256']=digest(job)
            path=prepared_root/f'checkpoint-{checkpoint}/prepared/user-1.json';path.parent.mkdir(parents=True)
            path.write_bytes(canonical(item));hashes[path.relative_to(prepared_root).as_posix()]=file_hash(path)
            items.append(item)
        plan={'source_archive_sha256':'a'*64,'inputs':{'documents':file_hash(documents),'profiles':file_hash(profiles),'b3':file_hash(b3)},
              'prepared_sha256':hashes,'implementation_sha256':source_snapshot()}
        (prepared_root/'replay_plan.json').write_bytes(canonical(plan))
        from types import SimpleNamespace
        args=SimpleNamespace(prepared=str(prepared_root),documents=str(documents),profiles=str(profiles),b3=str(b3),output=str(root/'exports'))
        return args,items

    def responses(self,args,items):
        from pathlib import Path
        from src.retrieval.online import canonical
        from src.app.service_b.replay import text_hash,SCHEMA
        for item in items:
            job=item['job'];raw=ScriptedModel().generate(job['prompt'])
            response={'schema_version':SCHEMA,'job_sha256':job['job_sha256'],'checkpoint':job['checkpoint'],'user_id':job['user_id'],
                      'checkpoint_files_sha256':job['checkpoint_files_sha256'],'model_settings':{'device':'cuda'},
                      'call':{'prompt_sha256':job['prompt_sha256'],'raw_text':raw,'raw_sha256':text_hash(raw),
                              'error_type':None,'error_message':None,'latency_ms':25}}
            path=Path(args.prepared)/f"checkpoint-{job['checkpoint']}/responses/user-1.json"
            path.parent.mkdir();path.write_bytes(canonical(response))

    def test_finalize_refuses_missing_explanations_instead_of_relabelling_old_text(self):
        from pathlib import Path
        from src.app.service_b.replay import finalize
        args,items=self.pipeline()
        with self.assertRaisesRegex(ReplayError,'responses are still missing'):finalize(args)
        self.assertFalse(Path(args.output).exists())

    def test_finalize_exports_valid_traces_and_separate_original_invalid_outputs(self):
        from pathlib import Path
        from src.app.service_b.replay import finalize
        args,items=self.pipeline();self.responses(args,items);finalize(args)
        for checkpoint in (750,1000,1250):
            directory=Path(args.output)/f'checkpoint-{checkpoint}'
            trace=json.loads((directory/'p2_trace.jsonl').read_text())
            self.assertEqual(trace['termination_reason'],'recommend')
            self.assertEqual(trace['events'][-2]['ranking_repair'],'stop_rule')
            self.assertEqual([e['movie_id'] for e in trace['events'][-1]['explanations']],list(range(51,41,-1)))
            repair=json.loads((directory/'ranking_repairs.jsonl').read_text())
            self.assertFalse(repair['strict_valid']);self.assertEqual(repair['repair'],'stop_rule')
            self.assertIn('original_raw_text',repair)
            manifest=json.loads((directory/'replay_manifest.json').read_text())
            self.assertFalse(manifest['official']);self.assertFalse(manifest['a18_enabled'])
            self.assertFalse((directory/'run_manifest.json').exists())

    def test_finalize_rejects_wrong_explanation_checkpoint_before_publishing(self):
        from pathlib import Path
        from src.app.service_b.replay import finalize
        args,items=self.pipeline();self.responses(args,items)
        path=Path(args.prepared)/'checkpoint-1000/responses/user-1.json'
        response=json.loads(path.read_text());response['checkpoint_files_sha256']='b'*64
        path.write_text(json.dumps(response))
        with self.assertRaisesRegex(ReplayError,'identity mismatch'):finalize(args)
        self.assertFalse(Path(args.output).exists())

    def test_replay_plan_rejects_changed_implementation(self):
        from pathlib import Path
        from src.app.service_b.replay import verified_prepared
        args,items=self.pipeline();path=Path(args.prepared)/'replay_plan.json'
        plan=json.loads(path.read_text());plan['implementation_sha256']={};path.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ReplayError,'implementation changed'):verified_prepared(Path(args.prepared),750)

    def test_explain_stops_after_failed_worker_recovery_and_leaves_job_pending(self):
        from pathlib import Path
        from types import SimpleNamespace
        from src.app.service_b.replay import generate_explanations
        from src.retrieval.online import canonical

        args,items=self.pipeline()
        service=Path(args.prepared).parent/'service.json'
        settings={'adapter_path':'synthetic','base_model':'synthetic','base_revision':'synthetic',
                  'device':'cuda','seed':1,'max_input_tokens':6144,'max_new_tokens':1024,
                  'call_timeout_seconds':300,'startup_timeout_seconds':300,'max_worker_restarts':2}
        service.write_bytes(canonical({'model':settings}))

        class FailedRecovery:
            def __init__(self, configured):
                self.settings=configured;self.identity={'files':{'adapter':'synthetic'}}
                self.runtime={};self.last_recovery=None;self.last_call_metrics=None;self.deadline=None
            def generate(self, prompt):
                self.last_recovery={'status':'failed','error_type':'RuntimeError',
                                    'error_message':'restart budget exhausted'}
                raise RuntimeError('restart budget exhausted')
            def close(self): pass

        explain=SimpleNamespace(prepared=args.prepared,checkpoint=750,service_config=str(service))
        with patch('src.app.service_b.replay.ProcessModel',FailedRecovery):
            with self.assertRaisesRegex(ReplayError,'remaining explanation jobs stay pending'):
                generate_explanations(explain)
        responses=Path(args.prepared)/'checkpoint-750/responses'
        self.assertFalse((responses/'user-1.json').exists())
        attempts=[json.loads(line) for line in (responses/'attempts.jsonl').read_text().splitlines()]
        self.assertEqual(attempts[-1]['status'],'batch_stopped_infrastructure')


if __name__=='__main__':unittest.main()
