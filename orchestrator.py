"""
Enhanced BPMN Orchestrator
Coordinates the 11 specialized agents through the BPMN generation workflow
"""

from crewai import Crew, Agent, Task
from agents import (
    BPMNAgents, BPMNTasks, deploy_to_camunda,
    validate_bpmn_xml, create_llm, add_camunda_namespace,
    ensure_process_executable, add_history_time_to_live
)
from session_memory import SessionMemory
from persistent_memory import PersistentMemory
from hybrid_llm import WeightedHybridGenerator, ensemble_enabled
from validation import validate_bpmn_comprehensive, detect_language
import streamlit as st
import re
import os
from config import Config

Config.validate()

# Set environment variables based on selected model
model_config = Config.get_current_model_config()
if model_config["provider"] == "openai":
    os.environ["OPENAI_API_KEY"] = Config.OPENAI_API_KEY
elif model_config["provider"] == "anthropic":
    os.environ["ANTHROPIC_API_KEY"] = Config.ANTHROPIC_API_KEY
elif model_config["provider"] == "google":
    os.environ["GOOGLE_API_KEY"] = Config.GOOGLE_API_KEY


class BPMNOrchestrator:
    """
    Coordinates 11 specialized agents.

    Primary path, in execution order:
      1. Generator          - creates the initial BPMN
      2. Edge Validator     - ensures every element is connected
      3. Reviewer           - checks fidelity to the description
      4. Diagram Layouter   - calculates coordinates
      5. Visualizer         - adds diagram-interchange elements
      6. Syntax Validator   - BPMN 2.0 conformance, after the parser passes
      7. Camunda Optimizer  - prepares for deployment

    Invoked conditionally:
      8. Fixer              - repairs whenever validation fails
      9. Improver           - reacts to engine rejections
     10. Deployer           - drives the Camunda deployment call
     11. Lane Designer      - swim lanes, for lane-aware generation

    Structural validation itself is NOT an agent: validate_bpmn_comprehensive in
    validation.py is deterministic, which is what keeps error strings stable
    enough for persistent_memory to hash into signatures.
    """

    def __init__(self, persistent_memory=None, use_persistent_memory=None,
                 use_ensemble=None):
        self.session_memory = SessionMemory()
        self.agents = BPMNAgents(self.session_memory)
        self.tasks = BPMNTasks(self.session_memory)
        self.max_fix_iterations = 5
        self.max_camunda_attempts = 3
        self.llm = create_llm(temperature=0.1)
        self.primary_orchestrator = self.create_primary_orchestrator()

        # Cross-session layer. Unlike session_memory it is NOT reset between
        # tasks: it is the store that lets one session's lessons reach the next.
        if persistent_memory is not None:
            self.persistent_memory = persistent_memory
        else:
            if use_persistent_memory is None:
                use_persistent_memory = os.environ.get(
                    "PROMOAGENT_PERSISTENT_MEMORY", "1") not in ("0", "false", "False")
            self.persistent_memory = PersistentMemory(enabled=use_persistent_memory)

        # Weighted hybrid generation. When on, the generation step runs on every
        # backbone that has credentials and the candidates are scored against each
        # other, instead of trusting whichever single model Config selected.
        if use_ensemble is None:
            use_ensemble = ensemble_enabled()
        self.use_ensemble = bool(use_ensemble)
        self.hybrid = None
        if self.use_ensemble:
            try:
                self.hybrid = WeightedHybridGenerator(
                    adapt=getattr(Config, "ENSEMBLE_ADAPT_WEIGHTS", True))
            except Exception:
                self.use_ensemble = False

    def create_primary_orchestrator(self):
        """Create the primary orchestrator agent"""
        return Agent(
            role="Primary BPMN Orchestrator",
            goal="Produce complete, valid BPMN matching requirements with proper visualization",
            backstory="""Primary orchestrator managing the complete BPMN workflow.
            Coordinates all 11 specialized agents to ensure:
            - Complete edge connections
            - Semantic accuracy
            - Proper swim lanes
            - Camunda compatibility
            - Valid diagram layout

            Workflow phases:
            1. Lane Design - Identify actors and create lanes
            2. Generation - Create BPMN structure
            3. Layout - Calculate coordinates
            4. Edge Validation - Ensure all edges exist
            5. Validation - Check structure
            6. Camunda Optimization - Prepare for deployment

            Output raw XML only, no markdown.""",
            verbose=True,
            allow_delegation=True,
            llm=self.llm
        )

    def reset_session(self):
        """Reset the session memory for a new process.

        The persistent knowledge base deliberately survives this call; only its
        per-session applied/overridden counters are cleared.
        """
        self.session_memory.reset()
        self.agents = BPMNAgents(self.session_memory)
        self.tasks = BPMNTasks(self.session_memory)
        self.primary_orchestrator = self.create_primary_orchestrator()
        if getattr(self, "persistent_memory", None):
            self.persistent_memory.reset_session_counters()

    def _augment_description_with_hints(self, description: str, log=None) -> str:
        """Append preventive modeling hints from the knowledge base, if any fit."""
        pm = getattr(self, "persistent_memory", None)
        if not pm or not pm.enabled:
            return description
        try:
            hints = pm.advice_for_generation(
                description, self.session_memory.detected_language)
        except Exception as exc:
            print(f"[persistent-memory] generation hints skipped: {exc}")
            return description
        if not hints:
            return description
        if log is not None:
            log.append("Applied preventive hints from persistent memory")
        return description + "\n\n" + hints

    def _note_retrieved_patterns(self, retrieved, fix_description, error_message,
                                 fix_log=None):
        """Record uptake now, and hold the patterns until the repair is judged.

        Whether the Fixer took the advice is decided here, by lexical overlap
        between the pattern's abstracted action and the fix the agent described.
        Whether the advice worked cannot be decided yet: it depends on the next
        validation. The patterns are returned so the caller can settle them once
        that result exists.
        """
        pm = getattr(self, "persistent_memory", None)
        if not pm or not pm.enabled or not retrieved:
            return None
        from persistent_memory import lexical_similarity
        for pattern, _score in retrieved:
            applied = lexical_similarity(pattern.repair_action, fix_description) >= 0.25
            try:
                pm.note_pattern_used(pattern.pattern_id, applied)
            except Exception as exc:
                print(f"[persistent-memory] uptake not recorded: {exc}")
                continue
            if fix_log is not None:
                fix_log.append(
                    "Pattern %s %s" % (pattern.error_signature,
                                       "applied" if applied else "overridden"))
        return (retrieved, error_message)

    def _settle_retrieved_patterns(self, pending, validation_result, fix_log=None):
        """Score the held patterns against what the next validation found.

        The pattern was retrieved for one specific failure, so the question is
        whether that failure survived the repair, not whether the model became
        valid: a model can shed the error a pattern addressed and still fail on
        an unrelated one. A pattern that clears its error is credited even when
        the run goes on to fail elsewhere.
        """
        pm = getattr(self, "persistent_memory", None)
        if not pending or not pm or not pm.enabled:
            return
        retrieved, error_message = pending
        remaining = "; ".join((validation_result or {}).get("errors", [])[:3])
        resolved = bool((validation_result or {}).get("valid")) or (
            remaining != error_message)
        for pattern, _score in retrieved:
            try:
                pm.record_pattern_outcome(pattern.pattern_id, resolved)
            except Exception as exc:
                print(f"[persistent-memory] outcome not recorded: {exc}")
                continue
            if fix_log is not None:
                fix_log.append(
                    "Pattern %s %s" % (pattern.error_signature,
                                       "resolved the error" if resolved
                                       else "left the error in place"))

    def finalize_session(self):
        """Abstract this session's repair episodes into the knowledge base.

        Called once a task is finished (successfully or not) so that what was
        learned outlives the session.
        """
        pm = getattr(self, "persistent_memory", None)
        if not pm or not pm.enabled:
            return []
        try:
            return pm.learn_from_session(self.session_memory)
        except Exception as exc:      # never let learning break a generation
            print(f"[persistent-memory] abstraction skipped: {exc}")
            return []

    def clean_xml_output(self, xml_string: str) -> str:
        """Remove markdown formatting from XML output"""
        if "```xml" in xml_string:
            match = re.search(r'```xml\s*(.*?)\s*```', xml_string, re.DOTALL)
            if match:
                return match.group(1).strip()
        elif "```" in xml_string:
            match = re.search(r'```\s*(.*?)\s*```', xml_string, re.DOTALL)
            if match:
                return match.group(1).strip()

        # Also try to extract just the XML part
        if '<?xml' in xml_string:
            start = xml_string.find('<?xml')
            # Find the closing definitions tag
            end = xml_string.rfind('</bpmn:definitions>')
            if end == -1:
                end = xml_string.rfind('</definitions>')
            if end != -1:
                return xml_string[start:end + len('</bpmn:definitions>')].strip()
            return xml_string[start:].strip()

        if '<bpmn:definitions' in xml_string:
            start = xml_string.find('<bpmn:definitions')
            end = xml_string.rfind('</bpmn:definitions>')
            if end != -1:
                return xml_string[start:end + len('</bpmn:definitions>')].strip()
            return xml_string[start:].strip()

        return xml_string.strip()

    def simple_bpmn_generation(self, description: str) -> tuple:
        """Simplified BPMN generation as fallback"""
        log = []
        try:
            generator = self.agents.create_generator_agent()
            gen_task = self.tasks.create_generation_task(description, generator)

            gen_crew = Crew(agents=[generator], tasks=[gen_task], verbose=False, max_execution_time=120)
            result = gen_crew.kickoff()
            bpmn_xml = self.clean_xml_output(str(result))
            log.append("Phase 1: Simple generation completed")

            return True, bpmn_xml, "Simple generation successful", log
        except Exception as e:
            log.append(f"Simple generation failed: {str(e)}")
            return False, "", f"Simple generation failed: {str(e)}", log

    def orchestrate_bpmn_generation(self, description: str) -> tuple:
        """
        Enhanced BPMN generation across the primary-path agents

        Workflow:
        1. Generator creates initial BPMN
        2. Edge Validator ensures all edges exist
        3. Diagram Layouter calculates coordinates
        4. Reviewer checks requirements
        5. Fixer repairs any issues
        6. Visualizer adds diagram elements
        7. Syntax Validator checks structure
        8. Camunda Optimizer prepares for deployment
        """
        log = []
        self.session_memory.original_description = description

        # Preventive retrieval: patterns learned while repairing earlier, similar
        # processes are offered to the Generator *before* the first validation,
        # so recurring mistakes are avoided rather than fixed after the fact.
        description = self._augment_description_with_hints(description, log)

        try:
            # Phase 1: Generate initial BPMN
            log.append("Phase 1: Generating initial BPMN...")
            bpmn_xml, gen_log = self._generate_candidate(description)
            log.extend(gen_log)
            log.append("Phase 1: Generated initial BPMN")

            # Phase 2: Validate edges and add missing ones
            log.append("Phase 2: Validating edges...")
            edge_validator = self.agents.create_edge_validator_agent()
            edge_task = self.tasks.create_edge_validation_task(bpmn_xml, edge_validator)

            edge_crew = Crew(agents=[edge_validator], tasks=[edge_task], verbose=False, max_execution_time=120)
            edge_result = edge_crew.kickoff()
            bpmn_xml = self.clean_xml_output(str(edge_result))
            log.append("Phase 2: Edges validated and fixed")

            # Phase 3: Review against requirements
            log.append("Phase 3: Reviewing against requirements...")
            reviewer = self.agents.create_reviewer_agent()
            review_task = self.tasks.create_review_task(bpmn_xml, reviewer)

            review_crew = Crew(agents=[reviewer], tasks=[review_task], verbose=False)
            review_result = str(review_crew.kickoff())

            if "VERDICT: NO_PASS" in review_result:
                # Fix based on review
                fixer = self.agents.create_fixer_agent()
                feedback = review_result.split("FEEDBACK:")[1] if "FEEDBACK:" in review_result else "Issues found"
                fix_task = self.tasks.create_fixing_task(bpmn_xml, feedback, fixer)

                fix_crew = Crew(agents=[fixer], tasks=[fix_task], verbose=False)
                fix_result = str(fix_crew.kickoff())

                if "FIXED_XML:" in fix_result:
                    bpmn_xml = self.clean_xml_output(fix_result.split("FIXED_XML:")[1].split("FIX_DESCRIPTION:")[0])
                    log.append("Phase 3: Fixed based on review feedback")
            else:
                log.append("Phase 3: Review passed")

            # Phase 4: Layout calculation
            log.append("Phase 4: Calculating diagram layout...")
            layouter = self.agents.create_diagram_layouter_agent()
            layout_task = self.tasks.create_layout_task(bpmn_xml, layouter)

            layout_crew = Crew(agents=[layouter], tasks=[layout_task], verbose=False)
            layout_result = layout_crew.kickoff()
            bpmn_xml = self.clean_xml_output(str(layout_result))
            log.append("Phase 4: Layout calculated")

            # Phase 5: Prepare for visualization
            log.append("Phase 5: Adding visualization elements...")
            visualizer = self.agents.create_visualizer_agent()
            viz_task = self.tasks.create_visualization_task(bpmn_xml, visualizer)

            viz_crew = Crew(agents=[visualizer], tasks=[viz_task], verbose=False)
            viz_result = viz_crew.kickoff()
            bpmn_xml = self.clean_xml_output(str(viz_result))
            log.append("Phase 5: Added diagram elements for visualization")

            # Phase 6: Validate syntax.
            #
            # Two stages. The deterministic parser runs first because it is fast,
            # reproducible, and produces the stable error strings the persistent
            # layer hashes into signatures. Only when it passes does the Syntax
            # Validator agent run, catching BPMN 2.0 conformance problems that are
            # well-formed as XML and therefore invisible to the parser.
            log.append("Phase 6: Validating syntax...")
            val_result = validate_bpmn_xml(bpmn_xml)
            syntax_error = None if val_result["valid"] else val_result["error"]

            if syntax_error is None:
                syntax_validator = self.agents.create_syntax_validator_agent()
                syntax_task = self.tasks.create_validation_task(bpmn_xml, syntax_validator)
                syntax_crew = Crew(agents=[syntax_validator], tasks=[syntax_task],
                                   verbose=False)
                verdict = str(syntax_crew.kickoff()).strip()
                if "VALID" not in verdict.upper()[:20]:
                    syntax_error = verdict
                    log.append("Phase 6: Syntax Validator reported conformance issues")

            if syntax_error is not None:
                fixer = self.agents.create_fixer_agent()
                fix_task = self.tasks.create_fixing_task(bpmn_xml, syntax_error, fixer)

                fix_crew = Crew(agents=[fixer], tasks=[fix_task], verbose=False)
                fix_result = str(fix_crew.kickoff())

                if "FIXED_XML:" in fix_result:
                    bpmn_xml = self.clean_xml_output(fix_result.split("FIXED_XML:")[1].split("FIX_DESCRIPTION:")[0])
                    log.append("Phase 6: Fixed syntax issues")
            else:
                log.append("Phase 6: Syntax valid")

            # Phase 7: Optimize for Camunda deployment
            log.append("Phase 7: Optimizing for Camunda...")
            optimizer = self.agents.create_camunda_optimizer_agent()
            opt_task = self.tasks.create_camunda_optimization_task(bpmn_xml, optimizer)

            opt_crew = Crew(agents=[optimizer], tasks=[opt_task], verbose=False)
            opt_result = opt_crew.kickoff()
            bpmn_xml = self.clean_xml_output(str(opt_result))
            log.append("Phase 7: Optimized for Camunda deployment")

            self.session_memory.current_bpmn_xml = bpmn_xml
            return True, bpmn_xml, "Generation successful", log

        except Exception as e:
            log.append(f"Error: {str(e)}")
            return False, "", f"Failed: {str(e)}", log

    def _run_generator(self, description: str, model_name=None) -> str:
        """One generation pass on a single backbone. Returns cleaned BPMN XML."""
        generator_agent = self.agents.create_generator_agent(model_name=model_name)
        generation_task = self.tasks.create_generation_task(description, generator_agent)
        crew = Crew(agents=[generator_agent], tasks=[generation_task], verbose=True)
        return self.clean_xml_output(str(crew.kickoff()))

    def _generate_candidate(self, description: str) -> tuple:
        """Generate BPMN, through the weighted ensemble when it is enabled.

        Returns (bpmn_xml, log_lines). Any ensemble failure falls back to the
        configured single model rather than aborting the run.
        """
        if not (self.use_ensemble and self.hybrid):
            return self._run_generator(description), []

        try:
            result = self.hybrid.generate(
                description,
                lambda model_name, desc: self._run_generator(desc, model_name),
                timeout=getattr(Config, "ENSEMBLE_TIMEOUT", 300),
            )
            log = ["Hybrid ensemble: " + line for line in result.log]
            self.session_memory.ensemble_winner = result.winner
            self.session_memory.ensemble_candidates = [
                {"model": c.model_name, "quality": round(c.quality, 4),
                 "agreement": round(c.agreement, 4), "weight": round(c.weight, 4),
                 "combined": round(c.combined, 6), "error": c.error}
                for c in result.candidates
            ]
            return result.bpmn_xml, log
        except Exception as e:
            return (self._run_generator(description),
                    [f"Hybrid ensemble unavailable ({type(e).__name__}: {e}); "
                     f"fell back to {Config.MODEL_NAME}."])

    def generate_and_review_bpmn(self, description: str) -> tuple:
        """Generate initial BPMN from process description and review it"""
        review_log = []
        max_generation_attempts = 3

        for attempt in range(max_generation_attempts):
            try:
                self.session_memory.original_description = description

                bpmn_xml, gen_log = self._generate_candidate(description)
                review_log.extend(gen_log)

                # Review the generated BPMN
                reviewer_agent = self.agents.create_reviewer_agent()
                review_task = self.tasks.create_review_task(bpmn_xml, reviewer_agent)

                review_crew = Crew(
                    agents=[reviewer_agent],
                    tasks=[review_task],
                    verbose=True
                )

                review_result = str(review_crew.kickoff())

                # Parse review result
                if "VERDICT: PASS" in review_result:
                    review_log.append(f"Generation attempt {attempt + 1}: Review PASSED")
                    self.session_memory.current_bpmn_xml = bpmn_xml
                    return True, bpmn_xml, "BPMN generated and reviewed successfully", review_log
                else:
                    # Extract feedback
                    feedback = ""
                    if "FEEDBACK:" in review_result:
                        feedback = review_result.split("FEEDBACK:")[1].strip()
                    review_log.append(f"Generation attempt {attempt + 1}: Review FAILED - {feedback}")

                    # Update the description with feedback for next attempt
                    if attempt < max_generation_attempts - 1:
                        description = f"{self.session_memory.original_description}\n\nIMPORTANT: Previous attempt failed review with feedback: {feedback}\nPlease ensure ALL mentioned steps and logic are included."
                        review_log.append("Regenerating with review feedback...")

            except Exception as e:
                review_log.append(f"Generation attempt {attempt + 1} failed: {str(e)}")
                if attempt == max_generation_attempts - 1:
                    return False, "", f"Generation failed after {max_generation_attempts} attempts", review_log

        # If we exhausted all attempts
        return False, bpmn_xml, f"Failed review after {max_generation_attempts} attempts", review_log

    def validate_and_fix_loop(self, bpmn_xml: str) -> tuple:
        """Execute the validation and fixing loop"""
        fix_log = []
        current_xml = bpmn_xml
        pending = None          # patterns awaiting the verdict on their repair

        for iteration in range(self.max_fix_iterations):
            # Validate current XML using comprehensive validator
            validation_result = validate_bpmn_comprehensive(current_xml)

            # This validation is the verdict on the previous iteration's repair,
            # so any patterns held from it can be credited or debited now.
            self._settle_retrieved_patterns(pending, validation_result, fix_log)
            pending = None

            if validation_result["valid"]:
                self.session_memory.is_valid_bpmn = True
                self.session_memory.current_bpmn_xml = current_xml
                fix_log.append(f"Iteration {iteration + 1}: Validation successful")
                return True, current_xml, fix_log

            # Record the validation failures
            errors = validation_result.get("errors", [])
            error_message = "; ".join(errors[:3])  # First 3 errors
            fix_log.append(f"Iteration {iteration + 1}: {error_message}")

            # Consult the cross-session knowledge base before repairing. Any
            # matched pattern is advisory context appended to the error, never
            # an automated edit, which preserves monotonic safety.
            retrieved = []
            advice = ""
            pm = getattr(self, "persistent_memory", None)
            if pm and pm.enabled:
                try:
                    retrieved = pm.retriever.retrieve(
                        error_message, current_xml,
                        self.session_memory.original_description,
                        self.session_memory.detected_language)
                    advice = pm.advice_for_repair(
                        error_message, current_xml,
                        self.session_memory.original_description,
                        self.session_memory.detected_language)
                    if advice:
                        fix_log.append(
                            f"Retrieved {len(retrieved)} repair pattern(s) from "
                            f"persistent memory")
                except Exception as exc:
                    print(f"[persistent-memory] retrieval skipped: {exc}")

            error_for_agent = (error_message + "\n\n" + advice) if advice else error_message

            # Use fixer agent to repair the XML
            try:
                fixer_agent = self.agents.create_fixer_agent()
                fixing_task = self.tasks.create_fixing_task(current_xml, error_for_agent, fixer_agent)

                crew = Crew(
                    agents=[fixer_agent],
                    tasks=[fixing_task],
                    verbose=True
                )

                result = crew.kickoff()
                result_str = str(result)

                # Parse the fix result
                if "FIXED_XML:" in result_str and "FIX_DESCRIPTION:" in result_str:
                    xml_match = re.search(r'FIXED_XML:\s*(.*?)\s*FIX_DESCRIPTION:', result_str, re.DOTALL)
                    desc_match = re.search(r'FIX_DESCRIPTION:\s*(.*?)$', result_str, re.DOTALL)

                    if xml_match and desc_match:
                        fixed_xml = xml_match.group(1).strip()
                        fix_description = desc_match.group(1).strip()

                        # Clean up XML
                        fixed_xml = self.clean_xml_output(fixed_xml)

                        # Record the fix attempt
                        self.session_memory.add_fix_attempt(
                            error_message=error_message,
                            fix_description=fix_description,
                            bpmn_xml=fixed_xml,
                            success=False
                        )

                        pending = self._note_retrieved_patterns(
                            retrieved, fix_description, error_message, fix_log)

                        current_xml = fixed_xml
                        fix_log.append(f"Fix applied: {fix_description}")
                    else:
                        fix_log.append("Failed to parse fix result from agent")
                        break
                else:
                    # Fallback: treat entire result as fixed XML
                    current_xml = self.clean_xml_output(result_str)
                    self.session_memory.add_fix_attempt(
                        error_message=error_message,
                        fix_description="Agent attempted general fix",
                        bpmn_xml=current_xml,
                        success=False
                    )
                    pending = self._note_retrieved_patterns(
                        retrieved, "Agent attempted general fix", error_message,
                        fix_log)
                    fix_log.append("Fix applied (fallback parsing)")

            except Exception as e:
                fix_log.append(f"Fix attempt failed: {str(e)}")
                break

        # The loop ran out of iterations, so the last repair never got a verdict
        # from the top of the loop. Validate once more so the patterns it used
        # are scored on their result rather than dropped.
        if pending is not None:
            self._settle_retrieved_patterns(
                pending, validate_bpmn_comprehensive(current_xml), fix_log)

        fix_log.append(f"Maximum fix iterations ({self.max_fix_iterations}) reached")
        return False, current_xml, fix_log

    def deploy_to_camunda_with_retry(self, bpmn_xml: str) -> tuple:
        """Enhanced Camunda deployment with optimization"""
        log = []
        current_xml = bpmn_xml

        try:
            optimizer = self.agents.create_camunda_optimizer_agent()
            deployer = self.agents.create_deployment_agent()

            for attempt in range(self.max_camunda_attempts):
                # Optimize
                opt_task = self.tasks.create_camunda_optimization_task(current_xml, optimizer)
                opt_crew = Crew(agents=[optimizer], tasks=[opt_task], verbose=False)
                opt_result = opt_crew.kickoff()
                current_xml = self.clean_xml_output(str(opt_result))

                # Apply additional Camunda fixes
                current_xml = add_camunda_namespace(current_xml)
                current_xml = ensure_process_executable(current_xml)
                current_xml = add_history_time_to_live(current_xml)

                # Deploy
                deployment_result = deploy_to_camunda(current_xml)

                # Record deployment attempt in session memory
                self.session_memory.add_camunda_attempt(
                    response_data=deployment_result,
                    success=deployment_result["success"]
                )

                if deployment_result["success"]:
                    log.append(f"Deployed on attempt {attempt + 1}")
                    return True, deployment_result, log

                # Fix based on error
                error = deployment_result.get("error", "Unknown error")
                log.append(f"Attempt {attempt + 1}: {error}")

                if attempt < self.max_camunda_attempts - 1:
                    improver = self.agents.create_improver_agent()
                    fix_task = self.tasks.create_improvement_task(current_xml, error, improver)

                    fix_crew = Crew(agents=[improver], tasks=[fix_task], verbose=False)
                    fix_result = fix_crew.kickoff()
                    current_xml = self.clean_xml_output(str(fix_result))
                    log.append("Fixed for Camunda")

        except Exception as e:
            log.append(f"Deployment failed: {str(e)}")

        return False, {"error": "Max attempts reached"}, log

    def execute_full_workflow(self, description: str) -> dict:
        """Execute the complete workflow, then abstract what was learned.

        Wraps the workflow so that every exit path (success, fallback exhaustion
        or exception) still writes this session's repair episodes back to the
        persistent knowledge base.
        """
        try:
            result = self._execute_full_workflow(description)
        finally:
            learned = self.finalize_session()
            if learned:
                print(f"[persistent-memory] abstracted {len(learned)} repair pattern(s)")
        pm = getattr(self, "persistent_memory", None)
        if pm and pm.enabled:
            result["persistent_memory_stats"] = pm.session_stats()
            result["patterns_learned"] = len(learned)
        return result

    def _execute_full_workflow(self, description: str) -> dict:
        """Execute the complete workflow with primary orchestration"""
        workflow_result = {
            "success": False,
            "bpmn_xml": "",
            "orchestration_log": [],
            "review_log": [],
            "fix_log": [],
            "deployment_log": [],
            "final_status": "",
            "session_memory": self.session_memory,
            "validation_result": None,
            "language": detect_language(description)
        }

        # Step 1: Try Primary Orchestrator first
        try:
            gen_success, bpmn_xml, gen_message, orchestration_log = self.orchestrate_bpmn_generation(description)
            workflow_result["orchestration_log"] = orchestration_log
        except Exception as e:
            orchestration_log = [f"Orchestration failed: {str(e)}"]
            workflow_result["orchestration_log"] = orchestration_log
            gen_success = False

        if not gen_success:
            # Fallback 1: Simple generation
            gen_success, bpmn_xml, gen_message, simple_log = self.simple_bpmn_generation(description)
            workflow_result["orchestration_log"].extend(simple_log)

        if not gen_success:
            # Fallback 2: Traditional generation with review
            gen_success, bpmn_xml, gen_message, review_log = self.generate_and_review_bpmn(description)
            workflow_result["review_log"] = review_log

        if not gen_success:
            workflow_result["final_status"] = f"Generation/Review failed: {gen_message}"
            return workflow_result

        workflow_result["bpmn_xml"] = bpmn_xml

        # Step 2: Validate and fix loop
        val_success, final_xml, fix_log = self.validate_and_fix_loop(bpmn_xml)
        workflow_result["fix_log"] = fix_log
        workflow_result["bpmn_xml"] = final_xml

        # Store comprehensive validation result
        workflow_result["validation_result"] = validate_bpmn_comprehensive(final_xml)

        if not val_success:
            # Even if validation isn't perfect, we might still have usable XML
            if final_xml and '<?xml' in final_xml or '<bpmn:definitions' in final_xml:
                workflow_result["success"] = True
                workflow_result["final_status"] = "Generated with warnings (some validation issues remain)"
            else:
                workflow_result["final_status"] = "Validation/fixing failed after maximum attempts"
            return workflow_result

        # Step 3: Deploy to Camunda (optional - only if Camunda is available)
        try:
            deploy_success, deploy_result, deployment_log = self.deploy_to_camunda_with_retry(final_xml)
            workflow_result["deployment_log"] = deployment_log

            if deploy_success:
                workflow_result["success"] = True
                workflow_result["final_status"] = "Successfully deployed to Camunda"
            else:
                # Still successful if BPMN is valid, just deployment failed
                workflow_result["success"] = True
                workflow_result["final_status"] = "BPMN generated successfully (Camunda deployment failed)"
        except Exception as e:
            # Camunda not available - that's OK
            workflow_result["success"] = True
            workflow_result["final_status"] = "BPMN generated successfully (Camunda not available)"
            workflow_result["deployment_log"] = [f"Camunda deployment skipped: {str(e)}"]

        return workflow_result

    def generate_with_lanes(self, description: str) -> tuple:
        """
        Generate BPMN with explicit lane design phase

        Uses Lane Designer agent before generation
        """
        log = []
        self.session_memory.original_description = description

        try:
            # Phase 1: Design lanes
            log.append("Phase 1: Designing swim lanes...")
            lane_designer = self.agents.create_lane_designer_agent()
            lane_task = self.tasks.create_lane_design_task(description, lane_designer)

            lane_crew = Crew(agents=[lane_designer], tasks=[lane_task], verbose=False)
            lane_result = lane_crew.kickoff()
            lane_design = str(lane_result)
            log.append("Phase 1: Lanes designed")

            # Phase 2: Generate with lane info
            enhanced_description = f"{description}\n\nLANE DESIGN:\n{lane_design}"
            return self.orchestrate_bpmn_generation(enhanced_description)

        except Exception as e:
            log.append(f"Lane design failed: {str(e)}")
            # Fall back to standard generation
            return self.orchestrate_bpmn_generation(description)
